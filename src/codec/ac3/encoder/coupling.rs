//! Coupling, clause 6.4: from some frequency on, channels share one set of
//! coefficients, and each only has its own loudness in every band. High up the
//! ear follows how loud a sound is far better than its phase, so at low rates
//! this keeps sound that would have to be left out otherwise.

use std::ops::Range;

use super::exponents::Kind;
use super::listen::{Bands, Halves};
use super::part::Part;
use super::rough::{self, by_bin, Rough};
use super::transform::{Spectra, Spectrum};
use super::BLOCKS;
use crate::avx2::{self, Kernel};
use crate::codec::ac3::allocation::{BANDS, BAND_OF_BIN};
use crate::codec::ac3::header::BLOCK;
use crate::codec::sound_coding::cost::audible;
use crate::codec::sound_coding::math::sum;

/// The most channels that can be coupled.
pub(super) const FULL: usize = 5;
/// The most bands with a loudness of their own.
const COUPLED: usize = 12;
/// The sub-bands of 12 coefficients at which bands begin and end: a choice that
/// goes with how finely the ear tells frequencies apart, and with the bands of
/// the bit allocation.
const EDGES: [usize; COUPLED + 1] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 18];
/// The first sub-band after which coupling can end.
const FIRST_END: usize = 3;

/// The first coefficient of a sub-band.
const fn first_bin(sub_band: usize) -> usize {
    37 + 12 * sub_band
}

/// The band of the bit allocation that begins where a sub-band does.
fn allocation_band(sub_band: usize) -> usize {
    match first_bin(sub_band) {
        253 => BANDS,
        bin => usize::from(BAND_OF_BIN[bin]),
    }
}

/// The coefficients of a coupled band.
fn bins(band: usize) -> Range<usize> {
    first_bin(EDGES[band])..first_bin(EDGES[band + 1])
}

/// The bands of the bit allocation in a coupled band.
fn allocation_bands(band: usize) -> Range<usize> {
    allocation_band(EDGES[band])..allocation_band(EDGES[band + 1])
}

/// How loud a channel is in each band, next to what is shared.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct Coordinates {
    /// `mstrcplco`.
    pub master: u8,
    /// `cplcoexp` and `cplcomant`.
    pub codes: [(u8, u8); COUPLED],
}

impl Coordinates {
    /// The closest there are to `gains`.
    fn new(gains: &[f32]) -> Coordinates {
        // The number of leading zeros of a fraction.
        let zeros = |gain: f32| 126 - ((gain / 8.0).clamp(1e-9, 0.999).to_bits() >> 23) as i32;
        let master = gains.iter().map(|&gain| zeros(gain)).min().unwrap_or(0).clamp(0, 11) / 3;
        let mut codes = [(15, 0); COUPLED];
        for (code, &gain) in codes.iter_mut().zip(gains) {
            let value = gain / 8.0 * ((3 * master) as f32).exp2();
            let exponent = zeros(value * 8.0).min(15);
            *code = if exponent == 15 {
                (15, ((value * 15f32.exp2() * 16.0).round() as u8).min(15))
            } else {
                match (value * (exponent as f32).exp2() * 32.0).round() as u8 {
                    // Up to the next power of two.
                    32.. if exponent > 0 => (exponent as u8 - 1, 0),
                    mantissa => (exponent as u8, mantissa.saturating_sub(16).min(15)),
                }
            };
        }
        Coordinates { master: master as u8, codes }
    }

    fn gain(&self, band: usize) -> f32 {
        let (exponent, mantissa) = self.codes[band];
        let mantissa = f32::from(mantissa);
        let mantissa = if exponent == 15 { mantissa / 16.0 } else { (mantissa + 16.0) / 32.0 };
        8.0 * mantissa * (-f32::from(exponent + 3 * self.master)).exp2()
    }
}

/// How the channels of a frame are coupled.
pub(super) struct Coupling {
    /// Which channels are.
    pub members: [bool; FULL],
    /// The bands with a loudness of their own, among all there can be.
    bands: Range<usize>,
    /// The blocks with new coordinates, and what they are by channel; the first
    /// is for the first band there is.
    pub news: [bool; BLOCKS],
    pub coordinates: [[Coordinates; FULL]; BLOCKS],
    /// In which bands the right channel has the opposite sign.
    flipped: [bool; COUPLED],
}

impl Coupling {
    /// The sub-bands it goes over.
    pub(super) fn sub_bands(&self) -> Range<usize> {
        EDGES[self.bands.start]..EDGES[self.bands.end]
    }

    /// Whether a sub-band belongs to the same band as the one below it.
    pub(super) fn is_joined(sub_band: usize) -> bool {
        !EDGES.contains(&sub_band)
    }

    /// How many bands there are.
    pub(super) fn count(&self) -> usize {
        self.bands.len()
    }

    /// The signs of the right channel by band, if any of them is different.
    pub(super) fn signs(&self) -> Option<&[bool]> {
        let flipped = &self.flipped[self.bands.clone()];
        flipped.contains(&true).then_some(flipped)
    }

    /// What the shared part and those of the channels consist of.
    pub(super) fn kind(&self) -> Kind {
        Kind::Coupling(first_bin(self.sub_bands().start), first_bin(self.sub_bands().end))
    }

    pub(super) fn own_kind(&self) -> Kind {
        Kind::Full(first_bin(self.sub_bands().start))
    }
}

/// What each band of a channel, or of a pair, costs: if it is sent, with its
/// exponents, and if it is left out.
pub(super) struct Costs {
    pub sent: Bands,
    pub left_out: Bands,
}

/// A channel that may be coupled: its coefficients and how audible noise is.
#[derive(Clone, Copy)]
pub(super) struct Member<'a> {
    pub channel: usize,
    pub spectra: &'a Spectra,
    pub audibility: &'a [Halves; BLOCKS],
    /// Whether that is the same as in the block before.
    pub steady: [bool; BLOCKS],
}

/// A number for each coupled band.
type ByBand = [f32; COUPLED];

/// Sums over the coefficients of each band, from the first block up to some
/// block. The last three are what an error consists of, weighted by how audible
/// it is.
#[derive(Clone, Copy, Default)]
struct Sums {
    own: ByBand,
    shared: ByBand,
    heard_own: ByBand,
    heard_product: ByBand,
    heard_shared: ByBand,
}

/// What there is to know about the members before anything is decided.
struct Compared {
    shared: Spectra,
    sums: [[Sums; BLOCKS + 1]; FULL],
    flipped: [bool; COUPLED],
}

/// The sums of the products of two spectra in every coupled band.
struct Products<'a> {
    a: &'a Spectrum,
    b: &'a Spectrum,
}

/// Sub-bands there are.
const SUB_BANDS: usize = 18;

impl Kernel for Products<'_> {
    type Output = ByBand;

    #[inline(always)]
    fn run(self) -> ByBand {
        let mut out = [0.0; SUB_BANDS];
        let sub_bands = self.a[first_bin(0)..].as_chunks::<12>().0.iter().zip(self.b[first_bin(0)..].as_chunks::<12>().0);
        for (out, (a, b)) in out.iter_mut().zip(sub_bands) {
            let four: [f32; 4] = std::array::from_fn(|i| a[i] * b[i] + a[i + 4] * b[i + 4] + a[i + 8] * b[i + 8]);
            *out = (four[0] + four[1]) + (four[2] + four[3]);
        }
        // Only the last of the coupled bands have more than one.
        std::array::from_fn(|band| out[EDGES[band]..EDGES[band + 1]].iter().sum())
    }
}

fn products(a: &Spectrum, b: &Spectrum) -> ByBand {
    avx2::run(Products { a, b })
}

/// Adds a member to what is shared, with a factor for each coefficient.
struct Mix<'a> {
    own: &'a Spectrum,
    factors: &'a [f32; BLOCK],
    shared: &'a mut Spectrum,
}

impl Kernel for Mix<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for ((shared, own), factor) in self.shared.iter_mut().zip(self.own).zip(self.factors) {
            *shared += factor * own;
        }
    }
}

/// Makes the shared coefficients and compares them with those of each member.
/// `signs` tells whether the second one can have the opposite sign.
fn compare(members: &[Member], signs: bool) -> Compared {
    let mut out = Compared { shared: [[0.0; BLOCK]; BLOCKS], sums: [[Sums::default(); BLOCKS + 1]; FULL], flipped: [false; COUPLED] };
    let share = 1.0 / members.len() as f32;
    let mut factors = [[share; BLOCK]; 2];
    let mut sign = [1.0; COUPLED];
    if let (true, [left, right]) = (signs, members) {
        let mut sums = [0.0; COUPLED];
        for (left, right) in left.spectra.iter().zip(right.spectra) {
            sums.iter_mut().zip(products(left, right)).for_each(|(sum, product)| *sum += product);
        }
        for band in (0..COUPLED).filter(|&band| sums[band] < 0.0) {
            out.flipped[band] = true;
            sign[band] = -1.0;
            factors[1][bins(band)].fill(-share);
        }
    }
    for (i, member) in members.iter().enumerate() {
        for (shared, own) in out.shared.iter_mut().zip(member.spectra) {
            avx2::run(Mix { own, factors: &factors[usize::from(i == 1)], shared });
        }
    }
    let energy = out.shared.each_ref().map(|shared| products(shared, shared));
    for (i, (member, sums)) in members.iter().zip(&mut out.sums).enumerate() {
        let mut heard = [0.0; COUPLED];
        for n in 0..BLOCKS {
            if !member.steady[n] {
                heard = std::array::from_fn(|band| {
                    let bands = allocation_bands(band);
                    let sums = member.audibility[n].each_ref().map(|half| half[bands.clone()].iter().sum::<f32>());
                    0.5 / bands.len() as f32 * (sums[0] + sums[1])
                });
            }
            let own = products(&member.spectra[n], &member.spectra[n]);
            let mut product = products(&member.spectra[n], &out.shared[n]);
            if i == 1 {
                product.iter_mut().zip(sign).for_each(|(product, sign)| *product *= sign);
            }
            let (before, after) = sums.split_at_mut(n + 1);
            let (before, after, energy) = (&before[n], &mut after[0], &energy[n]);
            for band in 0..COUPLED {
                after.own[band] = before.own[band] + own[band];
                after.shared[band] = before.shared[band] + energy[band];
                after.heard_own[band] = before.heard_own[band] + heard[band] * own[band];
                after.heard_product[band] = before.heard_product[band] + heard[band] * product[band];
                after.heard_shared[band] = before.heard_shared[band] + heard[band] * energy[band];
            }
        }
    }
    out
}

impl Compared {
    /// The factors that give a member its own energy in each band, over a few
    /// blocks, and how audible what is wrong then is.
    #[inline(always)]
    fn gains(&self, member: usize, blocks: Range<usize>) -> (ByBand, ByBand) {
        let (from, to) = (&self.sums[member][blocks.start], &self.sums[member][blocks.end]);
        let over = |of: fn(&Sums) -> &ByBand| -> ByBand { std::array::from_fn(|band| of(to)[band] - of(from)[band]) };
        let (own, shared) = (over(|sums| &sums.own), over(|sums| &sums.shared));
        let gains: ByBand = std::array::from_fn(|band| (own[band].max(0.0) / (shared[band] + 1e-20)).sqrt().min(MOST_GAIN));
        let (own, product, shared) = (over(|sums| &sums.heard_own), over(|sums| &sums.heard_product), over(|sums| &sums.heard_shared));
        let errors = std::array::from_fn(|band| (own[band] - 2.0 * gains[band] * product[band] + gains[band] * gains[band] * shared[band]).max(0.0));
        (gains, errors)
    }
}

/// Works out what keeping coordinates for each run of blocks costs, by its
/// first and last block, in the bands in use.
struct Runs<'a> {
    compared: &'a Compared,
    count: usize,
    bands: Range<usize>,
    /// Partitions of all members and blocks together.
    partitions: &'a ByBand,
}

impl Kernel for Runs<'_> {
    type Output = [[f32; BLOCKS]; BLOCKS];

    #[inline(always)]
    fn run(self) -> [[f32; BLOCKS]; BLOCKS] {
        let Runs { compared, count, bands, partitions } = self;
        let mut out = [[0.0; BLOCKS]; BLOCKS];
        for (first, out) in out.iter_mut().enumerate() {
            for (last, out) in out.iter_mut().enumerate().skip(first) {
                let mut all = [0.0; COUPLED];
                for i in 0..count {
                    let (_, errors) = compared.gains(i, first..last + 1);
                    for (all, error) in all.iter_mut().zip(errors) {
                        *all += error;
                    }
                }
                let costs: ByBand = std::array::from_fn(|band| audible(all[band], partitions[band]));
                *out = costs[bands.clone()].iter().sum();
            }
        }
        out
    }
}

/// The largest coordinate.
const MOST_GAIN: f32 = 7.75;

/// Looks for the frequency from which on coupling is worth it, if there is one.
/// `apart` are the costs of the channels as they are. Fills the shared part.
pub(super) fn couple(
    members: &[Member],
    signs: bool,
    apart: &[&Costs],
    lowest: usize,
    partitions: &Bands,
    rough: &Rough,
    part: &mut Part,
) -> Option<Coupling> {
    if members.len() < 2 {
        return None;
    }
    let compared = compare(members, signs);
    // What each band costs, if there are coordinates for every three blocks.
    let mut errors = [0.0; COUPLED];
    let mut gains = [[[0.0; COUPLED]; BLOCKS]; FULL];
    for (i, gains) in gains.iter_mut().enumerate().take(members.len()) {
        for blocks in [0..3, 3..6] {
            let (own, more) = compared.gains(i, blocks.clone());
            gains[blocks].fill(own);
            for (error, more) in errors.iter_mut().zip(more) {
                *error += more;
            }
        }
    }
    let partitions: ByBand =
        std::array::from_fn(|band| sum(&partitions[allocation_bands(band)]) * (BLOCKS * members.len()) as f32);
    let audibility = shared_audibility(members, &gains);
    // Four blocks are enough to tell.
    let mut sums = rough::Sums::NONE;
    for [a, b] in [[0, 2], [3, 5]] {
        let bins = [by_bin(&audibility[a]), by_bin(&audibility[b])];
        rough.add([&compared.shared[a], &compared.shared[b]], bins.each_ref(), &mut sums);
    }
    let side_bits = COORDINATE_BITS * members.len() as f32;
    let costs = rough.costs(&sums);
    let coupled: ByBand = std::array::from_fn(|band| {
        let bins = bins(band);
        1.5 * sum(&costs[allocation_bands(band)])
            + ENVELOPE_KEPT * audible(errors[band], partitions[band])
            + rough.price * (side_bits + super::EXPONENT_BITS * bins.len() as f32)
    });

    // Everything counts from the first band that can be coupled, and next to
    // leaving all of it out.
    let gain = |costs: &Costs, bands: Range<usize>| sum(&costs.left_out[bands.clone()]) - sum(&costs.sent[bands]);
    let from = allocation_band(0);
    let best_apart: f32 = apart
        .iter()
        .map(|costs| (super::FIRST_END..=BANDS).map(|end| gain(costs, from..end)).fold(f32::MIN, f32::max))
        .sum();
    let mut best = (best_apart, 0..0);
    for start in (0..COUPLED).filter(|&start| EDGES[start] >= lowest) {
        let below: f32 = apart.iter().map(|costs| gain(costs, from..allocation_band(EDGES[start]))).sum();
        let mut all = below - rough.price * COUPLING_BITS;
        for band in start..COUPLED {
            let left_out: f32 = apart.iter().map(|costs| sum(&costs.left_out[allocation_bands(band)])).sum();
            all += left_out - coupled[band];
            if all > best.0 && EDGES[band + 1] >= FIRST_END {
                best = (all, start..band + 1);
            }
        }
    }
    let bands = best.1;
    if bands.is_empty() {
        return None;
    }
    // Now that the bands are known, send coordinates when it pays.
    let mut coupling = Coupling {
        members: [false; FULL],
        bands: bands.clone(),
        news: [false; BLOCKS],
        coordinates: [[Coordinates::default(); FULL]; BLOCKS],
        flipped: compared.flipped,
    };
    members.iter().for_each(|member| coupling.members[member.channel] = true);
    let bits = members.len() as f32 * (2.0 + 8.0 * bands.len() as f32);
    let mut paths = [(f32::MAX, 0); BLOCKS + 1];
    paths[0].0 = 0.0;
    let errors = avx2::run(Runs { compared: &compared, count: members.len(), bands: bands.clone(), partitions: &partitions });
    for (first, errors) in errors.iter().enumerate() {
        for (last, error) in errors.iter().enumerate().skip(first) {
            let all = paths[first].0 + ENVELOPE_KEPT * error + rough.price * bits;
            if all < paths[last + 1].0 {
                paths[last + 1] = (all, first);
            }
        }
    }
    let mut end = BLOCKS;
    while end > 0 {
        let first = paths[end].1;
        coupling.news[first] = true;
        for (i, member) in members.iter().enumerate() {
            let coordinates = Coordinates::new(&compared.gains(i, first..end).0[bands.clone()]);
            coupling.coordinates[first][member.channel] = coordinates;
            for (place, band) in bands.clone().enumerate() {
                gains[i][first..end].iter_mut().for_each(|gains| gains[band] = coordinates.gain(place));
            }
        }
        end = first;
    }
    part.kind = coupling.kind();
    part.audibility = shared_audibility(members, &gains);
    part.steady = std::array::from_fn(|n| !coupling.news[n] && members.iter().all(|member| member.steady[n]));
    part.spectra = compared.shared;
    Some(coupling)
}

/// How audible noise in the shared part is, which all members get at their own
/// loudness.
fn shared_audibility(members: &[Member], gains: &[[ByBand; BLOCKS]; FULL]) -> [Halves; BLOCKS] {
    // Where no one hears it, any noise will do, but not an endless one.
    let mut out = [[[1e-12; BANDS]; 2]; BLOCKS];
    for (member, gains) in members.iter().zip(gains) {
        let mut powers = [0.0; BANDS];
        for n in 0..BLOCKS {
            if n == 0 || gains[n] != gains[n - 1] {
                for (band, gain) in gains[n].iter().enumerate() {
                    powers[allocation_bands(band)].fill(gain * gain);
                }
            }
            for (out, own) in out[n].iter_mut().zip(&member.audibility[n]) {
                for ((out, own), power) in out.iter_mut().zip(own).zip(&powers) {
                    *out += power * own;
                }
            }
        }
    }
    out
}

/// Bits of the coordinates of a channel in a band.
const COORDINATE_BITS: f32 = 12.0;
/// Bits for coupling as such: where it is, and who takes part.
const COUPLING_BITS: f32 = 60.0;
/// How bad an error is that keeps the loudness of each band, next to noise of
/// the same energy.
const ENVELOPE_KEPT: f32 = 0.35;

/// Below this frequency in Hz the ear hears phases.
const LOWEST: f32 = 3500.0;

/// The first sub-band that may be coupled at a sample rate.
pub(super) fn lowest(sample_rate: u32) -> usize {
    let bin = LOWEST / (sample_rate as f32 / (2 * BLOCK) as f32);
    (0..EDGES[COUPLED - 1]).find(|&sub_band| first_bin(sub_band) as f32 >= bin).unwrap_or(EDGES[COUPLED - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinates_are_close_to_the_gains() {
        for scale in [1.0, 0.7, 0.13, 0.01, 0.0003] {
            let gains = [7.7, 7.3, 4.0, 1.0, 0.99, 0.52, 0.37, 0.02, 0.003].map(|gain: f32| scale * gain);
            let coordinates = Coordinates::new(&gains);
            for (band, gain) in gains.into_iter().enumerate() {
                let got = coordinates.gain(band);
                // Half a step of the five bits that a mantissa has with its
                // first one, which is not sent.
                assert!((got - gain).abs() <= 0.032 * gain, "{got}, not {gain}");
            }
        }
    }

    #[test]
    fn silent_bands_stay_silent() {
        let coordinates = Coordinates::new(&[1.0, 0.0]);
        assert_eq!((coordinates.gain(0), coordinates.gain(1)), (1.0, 0.0));
        assert_eq!(Coordinates::new(&[0.0]).gain(0), 0.0);
    }
}
