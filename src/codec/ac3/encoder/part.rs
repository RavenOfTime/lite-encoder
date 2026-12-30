//! One channel of a frame on its way through the encoder: its coefficients,
//! its exponents, and what every choice of quantizers would cost in each band.

use std::sync::OnceLock;

use super::exponents::{self, Exponents, Kind, Run, Words, MOST};
use super::listen::Halves;
use super::rough::{bins_of, by_bin, Rough};
use super::transform::Spectrum;
use super::BLOCKS;
use crate::avx2::{self, Kernel};
use crate::codec::ac3::allocation::{Curves, BANDS, BAND_OF_BIN, BAND_START, POINTERS};
use crate::codec::ac3::header::BLOCK;
use crate::codec::ac3::mantissas::BITS;
use crate::codec::sound_coding::math::log2;

/// Heights of a mask are counted in steps of 32 of the standard's units
/// (1.5 dB) from its floor up. At this one nothing is above it.
const TOP: i32 = 160;
/// Steps of the height for one step of an exponent.
const PER_EXPONENT: i32 = 4;

/// Quantizing noise and bits by how far a mask is above the level at which
/// nothing is sent: at every other height, from an even and from an odd one on.
pub(super) struct Tables {
    /// Mean square of the error of a mantissa. Far too large where nothing is
    /// sent.
    noise: [[f32; PLACES]; 2],
    /// Its bits.
    bits: [[f32; PLACES]; 2],
}

/// Places in the tables: as many as there can be levels between the finest
/// quantizer and none, with room for a whole window on both sides.
const PLACES: usize = WINDOW + 32 + WINDOW;
/// Heights looked at in one go, every other one.
pub(super) const WINDOW: usize = 24;

/// The place, twice counted, from which on nothing is sent.
const LAST: i32 = 2 * WINDOW as i32 + 63;

/// A number for each height of a window.
pub(super) type ByHeight = [f32; WINDOW];

/// Bits of a mantissa by quantizer. Three share a word with the first and the
/// second, two with the fourth.
fn mantissa_bits(quantizer: u8) -> f32 {
    match quantizer {
        0 => 0.0,
        1 => 5.0 / 3.0,
        2 => 7.0 / 3.0,
        3 => 3.0,
        4 => 3.5,
        5 => 4.0,
        more => f32::from(BITS[usize::from(more)]),
    }
}

/// Mean square of the error of a mantissa by quantizer: a twelfth of the square
/// of a step.
fn mantissa_noise(quantizer: u8) -> f32 {
    let step = match quantizer {
        0 => return 1e9,
        1 => 2.0 / 3.0,
        2 => 2.0 / 5.0,
        3 => 2.0 / 7.0,
        4 => 2.0 / 11.0,
        5 => 2.0 / 15.0,
        more => (1.0 - f32::from(BITS[usize::from(more)])).exp2(),
    };
    step * step / 12.0
}

pub(super) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        // The higher the mask, the coarser: the last place of the 64 in the
        // middle is one with nothing above the mask.
        let quantizer = |odd: usize, place: usize| POINTERS[(LAST - (2 * place + odd) as i32).clamp(0, 63) as usize];
        Tables {
            noise: std::array::from_fn(|odd| std::array::from_fn(|place| mantissa_noise(quantizer(odd, place)))),
            bits: std::array::from_fn(|odd| std::array::from_fn(|place| mantissa_bits(quantizer(odd, place)))),
        }
    })
}

/// Coefficients of a band with the same exponent.
#[derive(Clone, Copy)]
struct Alike {
    exponent: u8,
    /// How many are sent, in all blocks.
    sent: f32,
    /// How audible they are together, in each half of short blocks.
    energy: [f32; 2],
    /// How audible noise of one unit in each of them is.
    noise: [f32; 2],
}

/// The blocks of a run: they share exponents, and so a mask.
pub(super) struct Set {
    pub run: Run,
    /// As the decoder will have them.
    pub exponents: Exponents,
    pub words: Words,
    pub curves: Curves,
    /// Whether there are short blocks.
    halves: bool,
    /// The coefficients by band and exponent, and where each band's begin.
    alike: Vec<Alike>,
    first: [u16; BANDS + 1],
}

impl Set {
    fn new() -> Set {
        Set {
            run: Run { blocks: 0..0, strategy: 1 },
            exponents: [0; BLOCK],
            words: Words::default(),
            curves: Curves::default(),
            halves: false,
            alike: Vec::new(),
            first: [0; BANDS + 1],
        }
    }

    /// Adds the audible noise of a band to `noise`, and the bits of its
    /// mantissas to `bits`, for masks from the height `lowest` up.
    #[inline(always)]
    pub(super) fn add(&self, tables: &Tables, band: usize, lowest: i32, noise: &mut ByHeight, bits: &mut ByHeight) {
        for alike in &self.alike[usize::from(self.first[band])..usize::from(self.first[band + 1])] {
            // Where nothing of this exponent is above the mask any more is
            // `TOP - 4 e`.
            let place = lowest - (TOP - PER_EXPONENT * i32::from(alike.exponent)) + LAST;
            let place = place.clamp(0, 2 * (PLACES - WINDOW) as i32 + 1) as usize;
            let (odd, place) = (place & 1, place >> 1);
            let (own_noise, own_bits): (&ByHeight, &ByHeight) = match (tables.noise[odd][place..].first_chunk(), tables.bits[odd][place..].first_chunk()) {
                (Some(noise), Some(bits)) => (noise, bits),
                _ => continue,
            };
            for (out, bits) in bits.as_chunks_mut::<8>().0.iter_mut().zip(own_bits.as_chunks::<8>().0) {
                *out = std::array::from_fn(|i| out[i] + alike.sent * bits[i]);
            }
            for half in 0..1 + usize::from(self.halves) {
                // Left out, a coefficient is its own noise.
                let (energy, count) = (alike.energy[half], alike.noise[half]);
                for (out, noise) in noise.as_chunks_mut::<8>().0.iter_mut().zip(own_noise.as_chunks::<8>().0) {
                    *out = std::array::from_fn(|i| {
                        let noise = noise[i] * count;
                        out[i] + if noise < energy { noise } else { energy }
                    });
                }
            }
        }
    }
}

/// Bins, and as many bands, from the lowest on that a pair always sends as left
/// and right.
pub(super) const APART: usize = 13;

/// The role of a channel in a pair whose side can't be heard.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Twin {
    None,
    /// Has the mean of both.
    Leader,
    /// Has the same in the first bins, and nothing above them.
    Follower,
}

pub(super) struct Part {
    pub kind: Kind,
    pub spectra: [Spectrum; BLOCKS],
    /// The exponents of the coefficients as they are.
    limits: [Exponents; BLOCKS],
    /// Audibility of noise by block and band, for one unit of energy. Short
    /// blocks have two transforms, whose coefficients take turns: the even ones
    /// are heard in the first half of the block, the odd ones in the second.
    pub audibility: [Halves; BLOCKS],
    /// Whether it is the same as in the block before, as it mostly is.
    pub steady: [bool; BLOCKS],
    pub short: [bool; BLOCKS],
    /// Whether the first [`APART`] bins are sent by both channels of a pair and
    /// must come out alike.
    pub twin: Twin,
    /// The first `runs` of them are in use.
    sets: Vec<Set>,
    runs: Vec<Run>,
}

impl Part {
    pub(super) fn new(kind: Kind) -> Part {
        Part {
            kind,
            spectra: [[0.0; BLOCK]; BLOCKS],
            limits: [[0; BLOCK]; BLOCKS],
            audibility: [[[0.0; BANDS]; 2]; BLOCKS],
            steady: [false; BLOCKS],
            short: [false; BLOCKS],
            twin: Twin::None,
            sets: Vec::new(),
            runs: Vec::new(),
        }
    }

    pub(super) fn sets(&self) -> &[Set] {
        &self.sets[..self.runs.len()]
    }

    pub(super) fn sets_mut(&mut self) -> &mut [Set] {
        &mut self.sets[..self.runs.len()]
    }

    /// The bands the part has coefficients in.
    pub(super) fn bands(&self) -> std::ops::Range<usize> {
        bands(self.kind)
    }

    /// Choose exponents for coefficients that are final, at `price` for a bit,
    /// and work out what quantizing them would cost.
    ///
    /// The follower of a pair gets its leader, for the same exponents.
    pub(super) fn prepare(&mut self, leader: Option<&Part>, rough: &Rough, tight: bool) {
        let mut useful = [[0; BLOCK]; BLOCKS];
        let mut most = [MOST; BLOCK];
        for n in 0..BLOCKS {
            exponents::extract(&self.spectra[n], &mut self.limits[n]);
            if !self.steady[n] {
                most = self.most_useful(rough, n);
            }
            useful[n] = self.limits[n];
            for (useful, most) in useful[n].iter_mut().zip(&most) {
                *useful = (*useful).min(*most);
            }
        }
        match leader {
            Some(leader) => self.runs.clone_from(&leader.runs),
            None => exponents::plan(&self.limits, &useful, self.kind, tight, &mut self.runs),
        }
        while self.sets.len() < self.runs.len() {
            self.sets.push(Set::new());
        }
        for (i, (set, run)) in self.sets.iter_mut().zip(&self.runs).enumerate() {
            set.run = run.clone();
            let mut limit = self.limits[run.blocks.start];
            for other in &self.limits[run.blocks.clone()][1..] {
                for (limit, other) in limit.iter_mut().zip(other) {
                    *limit = (*limit).min(*other);
                }
            }
            if let Some(leader) = leader {
                limit[..APART].copy_from_slice(&leader.sets[i].exponents[..APART]);
            }
            exponents::encode(&limit, self.kind, run.strategy, &mut set.exponents, &mut set.words);
            set.halves = self.short[run.blocks.clone()].contains(&true);
            avx2::run(Sort { kind: self.kind, spectra: &self.spectra, audibility: &self.audibility, steady: &self.steady, set });
            let bins = self.kind.bins();
            set.curves.set_levels(&set.exponents, bins.start, bins.end);
        }
    }

    /// The largest exponents that matter in a block: smaller coefficients are
    /// below the noise that is worth leaving.
    fn most_useful(&self, rough: &Rough, block: usize) -> Exponents {
        let mut most = [MOST; BLOCK];
        let [first, second] = &self.audibility[block];
        for band in self.bands() {
            let bins = bins_of(band);
            let noise = rough.worthwhile[band] / (first[band].min(second[band]) * bins.len() as f32);
            // A coefficient that loud has this exponent.
            most[bins].fill((-0.5 * log2(noise.max(1e-30))).clamp(0.0, f32::from(MOST)) as u8);
        }
        most
    }
}

fn bands(kind: Kind) -> std::ops::Range<usize> {
    let bins = kind.bins();
    usize::from(BAND_OF_BIN[bins.start])..usize::from(BAND_OF_BIN[bins.end - 1]) + 1
}

/// Sorts the coefficients of a set by band and exponent.
struct Sort<'a> {
    kind: Kind,
    spectra: &'a [Spectrum; BLOCKS],
    audibility: &'a [Halves; BLOCKS],
    steady: &'a [bool; BLOCKS],
    set: &'a mut Set,
}

impl Kernel for Sort<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Sort { kind, spectra, audibility, steady, set } = self;
        let bins = kind.bins();
        let blocks = set.run.blocks.clone();
        let mut energies = [0.0f32; BLOCK];
        let mut audibility_of_bins = [0.0; BLOCK];
        for n in blocks.clone() {
            if n == blocks.start || !steady[n] {
                audibility_of_bins = by_bin(&audibility[n]);
            }
            for (out, (x, audibility)) in energies.iter_mut().zip(spectra[n].iter().zip(&audibility_of_bins)) {
                *out += x * x * audibility;
            }
        }
        set.alike.clear();
        set.first = [0; BANDS + 1];
        let mut sums = [NONE; 32];
        let odd = usize::from(set.halves);
        for band in bands(kind) {
            let mut noise = [0.0; 2];
            for halves in &audibility[blocks.clone()] {
                noise[0] += halves[0][band];
                noise[1] += halves[1][band];
            }
            let from = usize::from(BAND_START[band]).max(bins.start);
            let to = usize::from(BAND_START[band + 1]).min(bins.end);
            // The exponents there are, as bits.
            let mut there = 0u32;
            for (k, (&exponent, &energy)) in (from..to).zip(set.exponents[from..to].iter().zip(&energies[from..to])) {
                let exponent = usize::from(exponent & 31);
                there |= 1 << exponent;
                let half = k & odd;
                sums[exponent].energy[half] += energy;
                sums[exponent].noise[half] += 1.0;
            }
            while there != 0 {
                let exponent = there.trailing_zeros() as usize;
                there &= there - 1;
                let sum = std::mem::replace(&mut sums[exponent], NONE);
                let square = SQUARES[exponent];
                set.alike.push(Alike {
                    exponent: exponent as u8,
                    sent: (sum.noise[0] + sum.noise[1]) * blocks.len() as f32,
                    energy: sum.energy,
                    noise: [sum.noise[0] * noise[0] * square, sum.noise[1] * noise[1] * square],
                });
            }
            set.first[band + 1] = set.alike.len() as u16;
        }
    }
}

/// Nothing yet.
const NONE: Alike = Alike { exponent: 0, sent: 0.0, energy: [0.0; 2], noise: [0.0; 2] };

/// `4^-exponent`.
static SQUARES: [f32; 32] = {
    let mut table = [1.0; 32];
    let mut i = 1;
    while i < 32 {
        table[i] = table[i - 1] / 4.0;
        i += 1;
    }
    table
};
