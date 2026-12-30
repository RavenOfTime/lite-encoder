//! Coefficients to code words, clause 7.3.

use super::transform::Spectrum;
use crate::avx2::{self, Kernel};
use crate::codec::ac3::header::BLOCK;
use crate::codec::ac3::mantissas::BITS;
use crate::codec::sound_coding::bits::BitWriter;

/// Levels of the quantizers that have one in the middle.
const LEVELS: [u8; 6] = [1, 3, 5, 7, 11, 15];

/// A kind of word: one that several mantissas share, or one for each.
struct Word {
    /// What each mantissa counts for, and which place comes after its own.
    weights: [i32; 3],
    next: [u8; 3],
    /// The middle level, and the word in which all are.
    middle: i32,
    silence: i32,
}

/// Those of the quantizers 1, 2 and 4, and of all others.
static WORDS: [Word; 4] = [
    Word { weights: [9, 3, 1], next: [1, 2, 0], middle: 1, silence: 13 },
    Word { weights: [25, 5, 1], next: [1, 2, 0], middle: 2, silence: 62 },
    Word { weights: [11, 1, 0], next: [1, 0, 0], middle: 5, silence: 60 },
    Word { weights: [1, 0, 0], next: [0, 0, 0], middle: 0, silence: 0 },
];

/// How a quantizer turns a mantissa into a code: the whole number nearest to
/// `x * factor + middle`, no more than `most`, with the bits of `flip` turned
/// over.
#[derive(Clone, Copy)]
struct Quantizer {
    factor: f32,
    middle: f32,
    most: f32,
    flip: i32,
    /// Bits of the word, and its kind.
    bits: u8,
    word: u8,
}

static QUANTIZERS: [Quantizer; 16] = {
    let mut table = [Quantizer { factor: 0.0, middle: 0.0, most: 0.0, flip: 0, bits: 0, word: 3 }; 16];
    let mut q = 1;
    while q < 16 {
        let (bits, word) = match q {
            1 => (5, 0),
            2 => (7, 1),
            3 => (3, 3),
            4 => (7, 2),
            5 => (4, 3),
            _ => (BITS[q], 3),
        };
        table[q] = if q < 6 {
            let half = 0.5 * LEVELS[q] as f32;
            Quantizer { factor: half, middle: half - 0.5, most: LEVELS[q] as f32 - 1.0, flip: 0, bits, word }
        } else {
            // In two's complement.
            let half = 1i32 << (bits - 1);
            Quantizer { factor: half as f32, middle: half as f32, most: (2 * half - 1) as f32, flip: half, bits, word }
        };
        q += 1;
    }
    table
};

/// How to turn the coefficients of a channel into codes, for all blocks that
/// share exponents: see [`Quantizer`].
pub(super) struct Quantizers {
    factor: [f32; BLOCK],
    middle: [f32; BLOCK],
    most: [f32; BLOCK],
    flip: [i32; BLOCK],
    /// The bins that are sent, how many bits their words have, and the kinds of
    /// these. The first `count` are in use.
    sent: [(u8, u8, u8); BLOCK],
    count: usize,
    /// The bin after the last.
    end: usize,
}

impl Quantizers {
    /// Of the bins in use, nothing is sent of those whose quantizer is 0.
    pub(super) fn new(quantizers: &[u8; BLOCK], exponents: &[u8; BLOCK], bins: std::ops::Range<usize>) -> Quantizers {
        let mut out = Quantizers {
            factor: [0.0; BLOCK],
            middle: [0.0; BLOCK],
            most: [0.0; BLOCK],
            flip: [0; BLOCK],
            sent: [(0, 0, 0); BLOCK],
            count: 0,
            end: bins.end,
        };
        for (k, (&quantizer, &exponent)) in quantizers.iter().zip(exponents).enumerate().take(bins.end).skip(bins.start) {
            let by = &QUANTIZERS[usize::from(quantizer & 15)];
            out.factor[k] = by.factor * f32::from_bits((127 + u32::from(exponent)) << 23);
            out.middle[k] = by.middle;
            out.most[k] = by.most;
            out.flip[k] = by.flip;
            out.sent[out.count & 255] = (k as u8, by.bits, by.word);
            out.count += usize::from(quantizer != 0);
        }
        out
    }
}

/// Works out the codes of a block.
struct Quantize<'a> {
    spectrum: &'a Spectrum,
    by: &'a Quantizers,
    out: &'a mut [i32; BLOCK],
}

impl Kernel for Quantize<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Quantizers { factor, middle, most, flip, .. } = self.by;
        let by = factor.as_chunks::<8>().0.iter().zip(middle.as_chunks::<8>().0).zip(most.as_chunks::<8>().0.iter().zip(flip.as_chunks::<8>().0));
        let values = self.out.as_chunks_mut::<8>().0.iter_mut().zip(self.spectrum.as_chunks::<8>().0);
        for ((out, x), ((factor, middle), (most, flip))) in values.zip(by).take(self.by.end.div_ceil(8)) {
            *out = std::array::from_fn(|i| {
                // Louder than 1 is as loud as that. The sum with 2^23 has the
                // nearest whole number in its lowest bits.
                let code = x[i] * factor[i] + middle[i];
                let code = if code < most[i] { code } else { most[i] };
                let code = if code > 0.0 { code } else { 0.0 };
                ((code + 8_388_608.0).to_bits() & 0xffff) as i32 ^ flip[i]
            });
        }
    }
}

/// The mantissas of a block as code words.
pub(super) struct Codes {
    /// Codes by bin of the channel at hand.
    codes: [i32; BLOCK],
    /// Words and their bits. The first `count` are in use.
    words: Vec<(i32, u8)>,
    count: usize,
    /// By kind of word: the last one, and the place of the next mantissa in it.
    open: [(usize, u8); 4],
}

impl Codes {
    pub(super) fn new() -> Codes {
        Codes { codes: [0; BLOCK], words: Vec::new(), count: 0, open: [(0, 0); 4] }
    }

    /// Begins a block.
    pub(super) fn start(&mut self) {
        self.count = 0;
        self.open = [(0, 0); 4];
    }

    /// Adds the coefficients of a channel.
    pub(super) fn add(&mut self, spectrum: &Spectrum, by: &Quantizers) {
        avx2::run(Quantize { spectrum, by, out: &mut self.codes });
        let sent = &by.sent[..by.count];
        self.words.resize((self.count + sent.len() + 1).max(self.words.len()), (0, 0));
        // Kinds of words come in no order a processor could guess, so there are
        // no branches for them.
        for &(bin, bits, kind) in sent {
            let kind = usize::from(kind & 3);
            let word = &WORDS[kind];
            let (last, place) = self.open[kind];
            let at = if place == 0 { self.count } else { last };
            // The rest of a new word stands for silence until others come.
            self.words[self.count] = (word.silence, bits);
            self.count += usize::from(place == 0);
            let place = usize::from(place) % 3;
            self.words[at].0 += (self.codes[usize::from(bin)] - word.middle) * word.weights[place];
            self.open[kind] = (at, word.next[place]);
        }
    }

    pub(super) fn write(&self, w: &mut BitWriter) {
        self.words[..self.count].iter().for_each(|&(word, bits)| w.put(word as u32, bits.into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::ac3::bits::BitReader;
    use crate::codec::ac3::mantissas::Groups;

    /// The decoder gets every mantissa to within half a step.
    #[test]
    fn mantissas_come_back() {
        let mut state = 5u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        // Three channels, whose shared words go on from one to the next.
        let quantizers: [[u8; BLOCK]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| (next() % 16) as u8));
        let exponents: [[u8; BLOCK]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| (next() % 25) as u8));
        let spectra = exponents.map(|exponents| exponents.map(|e| (next() as f32 / 2f32.powi(23) - 1.0) * (-f32::from(e)).exp2()));
        let mut codes = Codes::new();
        codes.start();
        for ((spectrum, quantizers), exponents) in spectra.iter().zip(&quantizers).zip(&exponents) {
            codes.add(spectrum, &Quantizers::new(quantizers, exponents, 0..BLOCK));
        }
        let mut w = BitWriter::new();
        codes.write(&mut w);
        let bits = w.bit_length();
        let bytes = w.finish();
        let (mut r, mut groups) = (BitReader::new(&bytes), Groups::default());
        for ((spectrum, quantizers), exponents) in spectra.iter().zip(&quantizers).zip(&exponents) {
            let mut out = [0.0; BLOCK];
            groups.read(&mut r, quantizers, exponents, &mut out);
            for i in 0..BLOCK {
                let half = match quantizers[i] {
                    0 => continue,
                    q @ 1..=5 => 1.0 / f32::from(LEVELS[usize::from(q)]),
                    // The highest code is a whole step below 1.
                    q => (1.0 - f32::from(BITS[usize::from(q)])).exp2(),
                };
                let error = (spectrum[i] - out[i]).abs() * f32::from(exponents[i]).exp2();
                assert!(error <= half * 1.0001, "{i}: {error} with quantizer {}", quantizers[i]);
            }
        }
        assert!(!groups.invalid && r.position() == bits);
    }
}
