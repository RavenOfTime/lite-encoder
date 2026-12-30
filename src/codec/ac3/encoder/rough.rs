//! Rough costs, for the decisions that come before the search: what each
//! coefficient takes in bits, and in noise that is left, at the price of a bit.

use super::listen::{Bands, Halves};
use super::transform::Spectrum;
use crate::avx2::{self, Kernel};
use crate::codec::ac3::allocation::{BANDS, BAND_START};
use crate::codec::ac3::header::BLOCK;
use crate::codec::sound_coding::cost::{audible, information, worthwhile};
use crate::codec::sound_coding::math::{energy, log2};

/// What information takes in practice, as a ratio.
const BITS_PER_INFORMATION: f32 = 1.1;

/// A number for every bin.
pub(super) type Bins = [f32; BLOCK];

/// The bins of a band.
pub(super) fn bins_of(band: usize) -> std::ops::Range<usize> {
    usize::from(BAND_START[band])..usize::from(BAND_START[band + 1])
}

/// The sums of the numbers in each band.
pub(super) struct ByBand<'a>(pub &'a Bins);

impl Kernel for ByBand<'_> {
    type Output = Bands;

    /// Bands come in five widths, one after the other. The loops for each are
    /// far faster than one that has to ask how wide a band is.
    #[inline(always)]
    fn run(self) -> Bands {
        let mut out = [0.0; BANDS];
        let (single, wider) = out.split_at_mut(SINGLE);
        single.copy_from_slice(&self.0[..SINGLE]);
        let (threes, wider) = wider.split_at_mut(7);
        let (sixes, wider) = wider.split_at_mut(6);
        let (twelves, widest) = wider.split_at_mut(4);
        add_up::<3>(&self.0[SINGLE..], threes);
        add_up::<6>(&self.0[49..], sixes);
        add_up::<12>(&self.0[85..], twelves);
        add_up::<24>(&self.0[133..], widest);
        out
    }
}

/// Bands of one bin.
const SINGLE: usize = 28;

#[inline(always)]
fn add_up<const WIDTH: usize>(bins: &[f32], out: &mut [f32]) {
    for (out, bins) in out.iter_mut().zip(bins.as_chunks::<WIDTH>().0) {
        let mut four = [0.0; 4];
        let (whole, rest) = bins.as_chunks::<4>();
        for bins in whole {
            for (sum, x) in four.iter_mut().zip(bins) {
                *sum += x;
            }
        }
        *out = (four[0] + four[1]) + (four[2] + four[3]) + rest.iter().sum::<f32>();
    }
}

/// Costs at one price.
pub(super) struct Rough {
    pub price: f32,
    /// Noise in a band that is worth leaving, in units of the threshold.
    pub worthwhile: Bands,
    /// One over the share of a bin in that.
    scale: Bins,
    /// The share of a bin in the noise of a band, and what this share costs.
    shares: Bands,
    costs: Bands,
}

/// Works out the noise worth leaving in each band, and what it costs.
struct Worthwhile<'a> {
    price: f32,
    lines: &'a Bands,
    partitions: &'a Bands,
}

impl Kernel for Worthwhile<'_> {
    type Output = [Bands; 2];

    #[inline(always)]
    fn run(self) -> [Bands; 2] {
        let mut noise = [0.0; BANDS];
        for (noise, (&lines, &partitions)) in noise.iter_mut().zip(self.lines.iter().zip(self.partitions)) {
            *noise = worthwhile(self.price, lines, partitions);
        }
        let mut costs = [0.0; BANDS];
        for (cost, (&noise, &partitions)) in costs.iter_mut().zip(noise.iter().zip(self.partitions)) {
            *cost = audible(noise, partitions);
        }
        [noise, costs]
    }
}

/// What coefficients cost, bin by bin.
#[derive(Clone)]
pub(super) struct Sums {
    /// The logarithms of what they are above the noise worth leaving, each plus
    /// one.
    logs: Bins,
    /// Their energy in units of this noise, and no more than 1 of each.
    energy: Bins,
    noise: Bins,
}

impl Sums {
    pub(super) const NONE: Sums = Sums { logs: [0.0; BLOCK], energy: [0.0; BLOCK], noise: [0.0; BLOCK] };
}

/// Adds two spectra to sums. Two of them share a logarithm, which is what takes
/// most of the time.
struct Add<'a> {
    scale: &'a Bins,
    spectra: [&'a Spectrum; 2],
    audibility: [&'a Bins; 2],
    sums: &'a mut Sums,
}

impl Kernel for Add<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Add { scale, spectra: [a, b], audibility: [heard_a, heard_b], sums } = self;
        let mut energies = [[0.0; BLOCK]; 2];
        for ((out, (x, heard)), scale) in energies[0].iter_mut().zip(a.iter().zip(heard_a)).zip(scale) {
            *out = x * x * heard * scale;
        }
        for ((out, (x, heard)), scale) in energies[1].iter_mut().zip(b.iter().zip(heard_b)).zip(scale) {
            *out = x * x * heard * scale;
        }
        let [a, b] = &energies;
        for (out, (a, b)) in sums.logs.iter_mut().zip(a.iter().zip(b)) {
            *out += log2((1.0 + a) * (1.0 + b));
        }
        for (out, (a, b)) in sums.energy.iter_mut().zip(a.iter().zip(b)) {
            *out += a + b;
        }
        for (out, (a, b)) in sums.noise.iter_mut().zip(a.iter().zip(b)) {
            *out += a.min(1.0) + b.min(1.0);
        }
    }
}

impl Rough {
    pub(super) fn new(price: f32, partitions: &Bands) -> Rough {
        let lines = std::array::from_fn(|band| bins_of(band).len() as f32);
        let [worthwhile, costs] = avx2::run(Worthwhile { price, lines: &lines, partitions });
        let share = |of: &Bands| std::array::from_fn(|band| of[band] / lines[band]);
        let (shares, costs) = (share(&worthwhile), share(&costs));
        let mut rough = Rough { price, worthwhile, scale: [0.0; BLOCK], shares, costs };
        for band in 0..BANDS {
            rough.scale[bins_of(band)].fill(lines[band] / worthwhile[band]);
        }
        rough
    }

    /// Adds two spectra to `sums`, by the audibility of noise in each.
    pub(super) fn add(&self, spectra: [&Spectrum; 2], audibility: [&Bins; 2], sums: &mut Sums) {
        avx2::run(Add { scale: &self.scale, spectra, audibility, sums });
    }

    /// What the coefficients of each band cost together, in bits and noise.
    pub(super) fn costs(&self, sums: &Sums) -> Bands {
        let (logs, noise) = (avx2::run(ByBand(&sums.logs)), avx2::run(ByBand(&sums.noise)));
        let bit = 0.5 * BITS_PER_INFORMATION * self.price;
        std::array::from_fn(|band| bit * logs[band] + self.costs[band] * noise[band])
    }

    /// How audible they are if they are left out.
    pub(super) fn all_lost(&self, sums: &Sums) -> Bands {
        let energy = avx2::run(ByBand(&sums.energy));
        std::array::from_fn(|band| self.shares[band] * energy[band])
    }

    /// The cost of a band of a block. The two halves of a short one share the
    /// level of the noise, but where nothing is as loud as that, it stays out.
    #[inline(always)]
    pub(super) fn band(&self, spectrum: &Spectrum, audibility: &Halves, band: usize, partitions: f32) -> f32 {
        let bins = bins_of(band);
        let audibility = [audibility[0][band], audibility[1][band]];
        let lines = bins.len() as f32;
        let mut energies = [0.0; 2];
        for k in bins.clone() {
            energies[k & 1] += spectrum[k] * spectrum[k];
        }
        // The noise of all lines together that is worth leaving, if it is in
        // both halves, or only in the louder one.
        let louder = usize::from(energies[1] > energies[0]);
        let mut noise = 2.0 * self.worthwhile[band] / audibility[louder];
        if energies[1 - louder] > 0.5 * noise {
            noise = 2.0 * self.worthwhile[band] / (audibility[0] + audibility[1]);
        }
        let left = (0..2).map(|half| energies[half].min(0.5 * noise) * audibility[half]).sum();
        self.price * information(&spectrum[bins], lines / noise) * BITS_PER_INFORMATION + audible(left, partitions)
    }
}

/// Audibility by bin: the even ones are heard in the first half of a block, the
/// odd ones in the second.
#[inline(always)]
pub(super) fn by_bin(halves: &Halves) -> Bins {
    let mut out = [0.0; BLOCK];
    for band in 0..BANDS {
        out[bins_of(band)].fill(halves[0][band]);
    }
    if halves[0] != halves[1] {
        for (k, out) in out.iter_mut().enumerate().skip(1).step_by(2) {
            *out = halves[1][usize::from(crate::codec::ac3::allocation::BAND_OF_BIN[k])];
        }
    }
    out
}

/// How audible a band is if it is left out.
#[inline(always)]
pub(super) fn lost(spectrum: &Spectrum, audibility: &Halves, band: usize) -> f32 {
    let bins = bins_of(band);
    let first = bins.start & 1;
    let values = &spectrum[bins];
    if audibility[0][band] == audibility[1][band] {
        return energy(values) * audibility[0][band];
    }
    values.iter().enumerate().map(|(k, x)| x * x * audibility[(first + k) & 1][band]).sum()
}
