//! Mantissas, clause 6.3, and the noise that stands in for those that were
//! too quiet to be sent.

use super::bits::BitReader;

/// `2^-exponent`, for the exponents 0 to 24.
pub(super) static SCALE: [f32; 25] = {
    let mut table = [1.0; 25];
    let mut i = 1;
    while i < 25 {
        table[i] = table[i - 1] / 2.0;
        i += 1;
    }
    table
};

/// The value of a symmetric quantizer's `code`: `levels` steps around zero.
/// The one code too many that some have stands for nothing, so for silence.
const fn level(code: usize, levels: usize) -> f32 {
    if code < levels {
        (2 * code as i32 + 1 - levels as i32) as f32 / levels as f32
    } else {
        0.0
    }
}

const fn single<const CODES: usize>(levels: usize) -> [f32; CODES] {
    let mut table = [0.0; CODES];
    let mut code = 0;
    while code < CODES {
        table[code] = level(code, levels);
        code += 1;
    }
    table
}

const fn triples<const CODES: usize>(levels: usize) -> [[f32; 3]; CODES] {
    let mut table = [[0.0; 3]; CODES];
    let mut code = 0;
    while code < CODES {
        table[code] = [
            level(code / (levels * levels), levels),
            level(code / levels % levels, levels),
            level(code % levels, levels),
        ];
        code += 1;
    }
    table
}

const fn pairs() -> [[f32; 2]; 128] {
    let mut table = [[0.0; 2]; 128];
    let mut code = 0;
    while code < 128 {
        table[code] = [level(code / 11, 11), level(code % 11, 11)];
        code += 1;
    }
    table
}

static THREE_LEVELS: [[f32; 3]; 32] = triples(3);
static FIVE_LEVELS: [[f32; 3]; 128] = triples(5);
static SEVEN_LEVELS: [f32; 8] = single(7);
static ELEVEN_LEVELS: [[f32; 2]; 128] = pairs();
static FIFTEEN_LEVELS: [f32; 16] = single(15);

/// Bits of the asymmetric quantizers, 6 to 15 (table 6.18).
pub(super) static BITS: [u8; 16] = [0, 0, 0, 0, 0, 0, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// Mantissas that share a code word with others. The rest of a word goes to
/// the next mantissa of the same kind in the block, whichever channel that is
/// in.
#[derive(Default)]
pub(super) struct Groups {
    threes: [f32; 3],
    threes_left: usize,
    fives: [f32; 3],
    fives_left: usize,
    elevens: [f32; 2],
    elevens_left: usize,
    /// Whether there was a code word that no encoder writes.
    pub(super) invalid: bool,
}

impl Groups {
    /// Reads one mantissa for each quantizer, and scales it by its exponent.
    /// Those without a quantizer become zero.
    pub(super) fn read(
        &mut self,
        r: &mut BitReader,
        quantizers: &[u8],
        exponents: &[u8],
        out: &mut [f32],
    ) {
        for ((&quantizer, &exponent), out) in quantizers.iter().zip(exponents).zip(out) {
            let mantissa = match quantizer {
                0 => 0.0,
                1 => {
                    if self.threes_left == 0 {
                        let code = r.read(5) as usize;
                        self.invalid |= code >= 27;
                        self.threes = THREE_LEVELS[code];
                        self.threes_left = 3;
                    }
                    self.threes_left -= 1;
                    self.threes[2 - self.threes_left]
                }
                2 => {
                    if self.fives_left == 0 {
                        let code = r.read(7) as usize;
                        self.invalid |= code >= 125;
                        self.fives = FIVE_LEVELS[code];
                        self.fives_left = 3;
                    }
                    self.fives_left -= 1;
                    self.fives[2 - self.fives_left]
                }
                3 => SEVEN_LEVELS[r.read(3) as usize],
                4 => {
                    if self.elevens_left == 0 {
                        let code = r.read(7) as usize;
                        self.invalid |= code >= 121;
                        self.elevens = ELEVEN_LEVELS[code];
                        self.elevens_left = 2;
                    }
                    self.elevens_left -= 1;
                    self.elevens[1 - self.elevens_left]
                }
                5 => FIFTEEN_LEVELS[r.read(4) as usize],
                _ => {
                    let bits = u32::from(BITS[usize::from(quantizer & 15)]);
                    r.read_signed(bits) as f32 * SCALE[bits as usize - 1]
                }
            };
            *out = mantissa * SCALE[usize::from(exponent)];
        }
    }
}

/// Noise that sounds random but is the same every time: a linear congruential
/// generator, started afresh for each frame. So a frame decodes to the same
/// samples whether or not the ones before it were decoded.
#[derive(Clone)]
pub(super) struct Noise {
    state: u32,
}

impl Noise {
    pub(super) fn new(seed: u32) -> Self {
        Noise { state: seed }
    }

    /// Evenly spread between -1 and 1.
    #[inline]
    pub(super) fn next(&mut self) -> f32 {
        self.state = self.state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.state as i32 as f32 * (1.0 / (1u32 << 31) as f32)
    }

    /// Noise in place of the mantissas without a quantizer, clause 6.3.4:
    /// spread between -0.707 and 0.707.
    pub(super) fn fill(
        &mut self,
        quantizers: &[u8],
        exponents: &[u8],
        gain: f32,
        out: &mut [f32],
    ) {
        let gain = gain * std::f32::consts::FRAC_1_SQRT_2;
        for ((&quantizer, &exponent), out) in quantizers.iter().zip(exponents).zip(out) {
            if quantizer == 0 {
                *out = self.next() * gain * SCALE[usize::from(exponent)];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_mantissas_are_shared_between_channels() {
        // Three levels: 1, 0, 2, then a word of its own for eleven levels
        // (3 and 10) that starts before the first group is used up.
        let word = (9 + 2) << 27 | (3 * 11 + 10) << 20 | 0b0110 << 16;
        let bytes = u32::to_be_bytes(word);
        let mut r = BitReader::new(&bytes);
        let mut groups = Groups::default();
        let mut out = [9.0; 4];
        groups.read(&mut r, &[1, 4, 0, 1], &[0, 1, 0, 2], &mut out);
        assert_eq!(out, [0.0, -2.0 / 11.0, 0.0, -0.5 / 3.0]);
        groups.read(&mut r, &[4, 1, 5], &[0; 3], &mut out);
        assert_eq!(out[..3], [10.0 / 11.0, 2.0 / 3.0, -2.0 / 15.0]);
        assert_eq!(r.position(), 16);
        assert!(!groups.invalid);
    }

    #[test]
    fn long_mantissas_are_signed_fractions() {
        let mut r = BitReader::new(&[0b1000_0011, 0xff, 0xff, 0x40, 0]);
        let mut out = [0.0; 3];
        Groups::default().read(&mut r, &[6, 15, 13], &[0, 1, 0], &mut out);
        assert_eq!(out[0], -1.0);
        // 0111 1111 1111 1111.
        assert_eq!(out[1], 32767.0 / 65536.0);
        // 1110 1000 0000.
        assert_eq!(out[2], -384.0 / 2048.0);
    }

    #[test]
    fn noise_only_fills_what_has_no_mantissa() {
        let mut noise = Noise::new(1);
        let mut out = [2.0; 4000];
        let mut quantizers = [0; 4000];
        quantizers[7] = 3;
        noise.fill(&quantizers, &[1; 4000], 1.0, &mut out);
        assert_eq!(out[7], 2.0);
        out[7] = 0.0;
        let limit = 0.5f32.sqrt() / 2.0;
        assert!(out.iter().all(|v| v.abs() <= limit));
        let power = out.iter().map(|v| v * v).sum::<f32>() / 4000.0;
        assert!((power / (limit * limit / 3.0) - 1.0).abs() < 0.05, "{power}");
        let mean = out.iter().sum::<f32>() / 4000.0;
        assert!(mean.abs() < 0.02, "{mean}");
    }
}
