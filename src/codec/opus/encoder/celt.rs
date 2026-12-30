//! One stream's CELT encoder (RFC 6716, section 5.3): from samples to frames.
//!
//! Everything is written in the order `CeltDecoder::decode` reads it. The only
//! state a decoder shares with it is the energies that were sent last.

use super::bands::write_shapes;
use super::budget::{Budget, Division};
use super::ear::{BandWeight, Ear, Heard, NEIGHBOURS};
use super::energy::{band_norms, log_energy, write_coarse, write_final, write_fine};
use super::mdct::forward;
use super::pitch::{self, PAST};
use super::range::{self, RangeEncoder};
use super::resolution::{self, Flags};
use super::stereo::apart_is_simpler;
use super::transient::{unevenness, Hidden};
use crate::codec::opus::celt::allocation::{
    allocate, band_caps, Allocation, AllocationChoices, Request,
};
use crate::codec::opus::celt::bands::Settings;
use crate::codec::opus::celt::energy::{self, Energies};
use crate::codec::opus::celt::mdct::OVERLAP;
use crate::codec::opus::celt::postfilter::Comb;
use crate::codec::opus::celt::pvq::Spread;
use crate::codec::opus::celt::tables::BAND_EDGES;
use crate::codec::opus::celt::{
    Shape, BANDS, BIT, DEEMPHASIS, FULL_SCALE, MAX_FRAME, RESOLUTION, SPREAD, TAP_SET, TRIM,
};

/// Samples no louder than this (102 dB below full scale) are silence.
const SILENT: f32 = 0.25 / FULL_SCALE;

/// How much worse one long block must be for a frame to be cut into short ones.
const SHORT_BLOCKS: f32 = 3.0;
/// Short blocks are not even looked at unless some band is this uneven.
const UNEVEN: f32 = 2.0;

/// How many bits a pitch filter must save, of which it takes about 20 itself, and
/// how many a frame must have for the filter to have its place for certain.
const COMB_BITS: f32 = 40.0;
const LEAST_FOR_COMB: f32 = 100.0;

/// What the encoder decides for one frame before it writes anything.
struct Choices {
    comb: Comb,
    transient: bool,
    spread: Spread,
    intensity: usize,
    dual_stereo: bool,
}

/// Both channels' samples, each after the 120 that overlap the last frame.
type Samples = [[f32; OVERLAP + MAX_FRAME]; 2];

/// Both channels' MDCT.
type Raw = [[f32; MAX_FRAME]; 2];

/// A frame's spectrum in one long block or in short ones.
struct Spectrum {
    /// The MDCT's values with every band's norm made 1, and those norms.
    spectra: [[f32; MAX_FRAME]; 2],
    norms: [[f32; BANDS]; 2],
    /// The norms as they are to be sent.
    wanted: Energies,
    weights: [BandWeight; BANDS],
    heard: Heard,
    resolution: Flags,
}

/// A frame ready to be written.
pub(super) struct Prepared {
    pub(super) shape: Shape,
    /// `None` is silence.
    sound: Option<(Choices, Box<Spectrum>)>,
}

impl Prepared {
    /// How much noise in each band is heard. `None` for silence.
    pub(super) fn weights(&self) -> Option<&[BandWeight; BANDS]> {
        self.sound.as_ref().map(|(_, spectrum)| &spectrum.weights)
    }
}

pub(super) struct CeltEncoder {
    channels: usize,
    /// What the decoder has of the last frame.
    sent: Energies,
    /// The pre-emphasis filter's last sample.
    emphasis: [f32; 2],
    /// The samples after that filter, the last frame's at the end.
    sound: [Vec<f32>; 2],
    /// The end of the last frame's samples after the pitch filter as well, which
    /// the next one starts with.
    tails: [[f32; OVERLAP]; 2],
    /// The last frame's pitch filter.
    comb: Comb,
    /// Where the last frame's coded bands ended.
    coded_end: usize,
    /// Its trim.
    trim: i32,
    ear: Ear,
    /// What the last frame still hides.
    hidden: Hidden,
}

pub(super) struct Frame {
    pub(super) data: Vec<u8>,
    pub(super) final_range: u32,
}

impl CeltEncoder {
    pub(super) fn new(channels: usize) -> Self {
        CeltEncoder {
            channels,
            sent: [[0.0; BANDS]; 2],
            emphasis: [0.0; 2],
            sound: [vec![0.0; PAST + MAX_FRAME], vec![0.0; PAST + MAX_FRAME]],
            tails: [[0.0; OVERLAP]; 2],
            comb: Comb::OFF,
            coded_end: 0,
            trim: 5,
            ear: Ear::new(),
            hidden: [[0.0; BANDS]; 2],
        }
    }

    /// Takes the next `120 << lm` samples of each channel and decides all that does
    /// not depend on the frame's size. The decoder plays them 120 samples late.
    /// `rate` is about how many bits there will be for each bin.
    pub(super) fn prepare(&mut self, input: &[&[f32]], rate: f32) -> Prepared {
        let size = input[0].len();
        let shape = Shape {
            start: 0,
            end: BANDS,
            lm: (size / OVERLAP).ilog2() as usize,
            channels: self.channels,
        };
        let mut loudest = 0.0f32;
        for (channel, input) in input.iter().enumerate() {
            let sound = &mut self.sound[channel];
            let held = sound.len();
            sound.copy_within(held - PAST.., 0);
            sound.truncate(PAST);
            let mut last = self.emphasis[channel];
            sound.extend(input.iter().map(|&value| {
                let value = value * FULL_SCALE;
                let sample = value - DEEMPHASIS * last;
                last = value;
                sample
            }));
            self.emphasis[channel] = last;
            let new = &sound[PAST - OVERLAP..];
            loudest = new.iter().fold(loudest, |most, value| most.max(value.abs()));
        }
        let sounds = std::mem::take(&mut self.sound);
        let prepared = self.choose(&sounds, shape, loudest, rate);
        self.sound = sounds;
        prepared
    }

    /// The frame at the end of `sounds`, whose loudest sample is `loudest`.
    fn choose(
        &mut self,
        sounds: &[Vec<f32>; 2],
        shape: Shape,
        loudest: f32,
        rate: f32,
    ) -> Prepared {
        let samples = self.filtered(sounds, Comb::OFF);
        if loudest <= SILENT * FULL_SCALE {
            self.keep(&samples, shape, Comb::OFF);
            return Prepared { shape, sound: None };
        }

        let long = self.transform(&samples, shape, 1);
        let long = self.analyse(long, shape, false, rate);
        let short = self.in_short_blocks(&samples, shape, &long, rate);
        let transient = short.is_some();
        let mut spectrum = short.unwrap_or(long);
        let mut comb = Comb::OFF;
        let bits = rate * ((OVERLAP * self.channels) << shape.lm) as f32;
        let filtered = if transient || bits < LEAST_FOR_COMB {
            None
        } else {
            self.without_pitch(sounds, shape, &spectrum, rate)
        };
        if let Some((found, samples, filtered)) = filtered {
            (comb, spectrum) = (found, filtered);
            self.keep(&samples, shape, comb);
        } else {
            self.keep(&samples, shape, comb);
        }
        self.ear.remember(&spectrum.heard);
        let choices = Choices {
            comb,
            transient,
            spread: spread_for(&spectrum.resolution, shape),
            // At low rates the bands above 3.2 kHz are cheaper as one.
            intensity: if rate < 0.4 { 12 } else { BANDS },
            dual_stereo: self.channels == 2 && apart_is_simpler(&spectrum.spectra, shape),
        };
        Prepared { shape, sound: Some((choices, Box::new(spectrum))) }
    }

    /// The new samples after a pitch filter, behind the last frame's.
    fn filtered(&self, sounds: &[Vec<f32>; 2], comb: Comb) -> Samples {
        let mut samples = [[0.0f32; OVERLAP + MAX_FRAME]; 2];
        for (channel, sound) in sounds.iter().enumerate().take(self.channels) {
            let (tail, new) = samples[channel].split_at_mut(OVERLAP);
            tail.copy_from_slice(&self.tails[channel]);
            pitch::take_out(sound, self.comb, comb, &mut new[..sound.len() - PAST]);
        }
        samples
    }

    /// Keeps what the next frame needs of this one's `samples`.
    fn keep(&mut self, samples: &Samples, shape: Shape, comb: Comb) {
        for (tail, samples) in self.tails.iter_mut().zip(samples) {
            tail.copy_from_slice(&samples[OVERLAP << shape.lm..][..OVERLAP]);
        }
        self.comb = comb;
    }

    /// The spectrum in short blocks, if that is better than the `long` one.
    fn in_short_blocks(
        &mut self,
        samples: &Samples,
        shape: Shape,
        long: &Spectrum,
        rate: f32,
    ) -> Option<Spectrum> {
        if shape.lm == 0 {
            return None;
        }
        let short = self.transform(samples, shape, 1 << shape.lm);
        let uneven = unevenness(&short, shape, &NEIGHBOURS, &mut self.hidden);
        if uneven.iter().all(|&uneven| uneven < UNEVEN) {
            return None;
        }
        let short = self.analyse(short, shape, true, rate);
        // What the noise costs in each case, with the same number of bits.
        let (mut one, mut many) = (0.0, 0.0);
        for (band, uneven) in uneven.iter().enumerate() {
            let weight = long.weights[band].noise + long.weights[band].apart;
            one += weight * long.resolution.spread[band] * uneven;
            many += weight * short.resolution.spread[band];
        }
        (one > SHORT_BLOCKS * many).then_some(short)
    }

    /// The best pitch filter, what it leaves of the samples and their spectrum, if
    /// that is better than the `plain` one.
    fn without_pitch(
        &mut self,
        sounds: &[Vec<f32>; 2],
        shape: Shape,
        plain: &Spectrum,
        rate: f32,
    ) -> Option<(Comb, Samples, Spectrum)> {
        let views = [&sounds[0][..], &sounds[1][..]];
        let comb = pitch::search(&views[..self.channels])?;
        let samples = self.filtered(sounds, comb);
        let raw = self.transform(&samples, shape, 1);
        let mut filtered = self.analyse(raw, shape, false, rate);

        // The noise is to be hidden by the sound itself, not by what the filter
        // leaves of it.
        filtered.heard = plain.heard;
        let gains = pitch::noise_gains(comb);
        // About the cost of a bin's noise when bits are worth as much elsewhere.
        let level = (-6.0 - 1.6 * rate).exp2();
        let mut saved = 0.0;
        for (band, gain) in gains.iter().enumerate() {
            let width = (BAND_EDGES[band + 1] - BAND_EDGES[band]) << shape.lm;
            let bins = (width * self.channels) as f32;
            let bits = |weight: &BandWeight, spread: f32| {
                let cost = (weight.noise + weight.apart) * spread / bins;
                0.6 * bins * (1.0 + cost / level).log2()
            };
            let energy =
                |norms: &[[f32; BANDS]; 2]| norms[0][band].powi(2) + norms[1][band].powi(2);
            let part = gain * energy(&filtered.norms) / (energy(&plain.norms) + 1e-15);
            let mut weight = plain.weights[band];
            saved += bits(&weight, plain.resolution.spread[band]);
            weight.noise *= part;
            weight.apart *= part;
            saved -= bits(&weight, filtered.resolution.spread[band]);
            filtered.weights[band] = weight;
        }
        (saved > COMB_BITS).then_some((comb, samples, filtered))
    }

    /// The spectrum in one long block or in short ones, interleaved.
    fn transform(&mut self, samples: &Samples, shape: Shape, blocks: usize) -> Raw {
        let size = OVERLAP << shape.lm;
        let mut raw = [[0.0f32; MAX_FRAME]; 2];
        for (raw, samples) in raw.iter_mut().zip(samples).take(self.channels) {
            forward(&samples[..size + OVERLAP], &mut raw[..size], blocks);
        }
        raw
    }

    /// What goes with a spectrum.
    fn analyse(&mut self, raw: Raw, shape: Shape, transient: bool, rate: f32) -> Spectrum {
        let size = OVERLAP << shape.lm;
        let blocks = if transient { 1 << shape.lm } else { 1 };
        let [left, right] = &raw;
        let views = [&left[..size], &right[..size]];
        let (weights, heard) = self.ear.listen(&views[..self.channels], shape, blocks);
        let mut spectra = raw;
        let mut norms = [[0.0; BANDS]; 2];
        let mut wanted: Energies = [[0.0; BANDS]; 2];
        for channel in 0..self.channels {
            let spectrum = &mut spectra[channel][..size];
            norms[channel] = band_norms(spectrum, shape);
            for band in 0..BANDS {
                let norm = norms[channel][band];
                wanted[channel][band] = log_energy(band, norm);
                let scale = 1.0 / (norm + 1e-15);
                let bins = BAND_EDGES[band] << shape.lm..BAND_EDGES[band + 1] << shape.lm;
                for value in &mut spectrum[bins] {
                    *value *= scale;
                }
            }
        }
        let resolution = resolution::choose(&spectra, shape, transient, 0.5 * rate);
        Spectrum { spectra, norms, wanted, weights, heard, resolution }
    }

    /// Writes a frame in `bytes` bytes. Frames must be written in the order they were
    /// prepared in. `None` would mean that it did not fit, which cannot happen.
    /// `effort` is that of `Budget::divide`.
    pub(super) fn write(
        &mut self,
        frame: Prepared,
        bytes: usize,
        effort: usize,
    ) -> Option<Frame> {
        let shape = frame.shape;
        let mut range = RangeEncoder::new(bytes);
        range.bit(frame.sound.is_none(), 15);
        let Some((choices, mut spectrum)) = frame.sound else {
            self.sent = [[energy::SILENCE; BANDS]; 2];
            let final_range = range.final_range();
            return Some(Frame { data: range.finish()?, final_range });
        };
        let wanted = &spectrum.wanted;
        let total_bits = range.total_bits();
        let transient = choices.transient;
        debug_assert!(choices.comb == Comb::OFF || range.tell() + 16 <= total_bits);
        if range.tell() + 16 <= total_bits {
            write_comb(&mut range, choices.comb);
        }
        if shape.lm > 0 && range.tell() + 3 <= total_bits {
            range.bit(transient, 3);
        }
        self.write_energies(&mut range, shape, wanted);
        let resolution = write_resolution(&mut range, shape, transient, &spectrum.resolution);
        if range.tell() + 4 <= total_bits {
            range.symbol(choices.spread as usize, &SPREAD, 5);
        }

        // From here on, amounts are in 1/8 bit.
        let caps = band_caps(shape);
        let frame_bits = total_bits * BIT;
        let budget = Budget {
            range: &range,
            shape,
            caps: &caps,
            last_end: self.coded_end,
            last_trim: self.trim,
            intensity: choices.intensity,
            dual_stereo: choices.dual_stereo,
            weights: &spectrum.weights,
        };
        let Division { boosts, trim } = budget.divide(effort);
        self.trim = trim;
        let (boosts, boosted_bits) = write_boosts(&mut range, shape, &caps, &boosts);
        let trim = if range.tell_frac() + 6 * BIT <= frame_bits - boosted_bits {
            range.symbol(trim as usize, &TRIM, 7);
            trim
        } else {
            5
        };
        let mut left = frame_bits - range.tell_frac() - 1;
        let collapse_reserve = if transient && shape.lm >= 2 && left >= (shape.lm as i32 + 2) * BIT
        {
            BIT
        } else {
            0
        };
        left -= collapse_reserve;
        let request = Request {
            total: left,
            boosts: &boosts,
            trim,
            caps: &caps,
        };
        let mut writer = AllocationWriter {
            range: &mut range,
            shape,
            last_end: self.coded_end,
            intensity: choices.intensity,
            dual_stereo: choices.dual_stereo,
        };
        let allocation: Allocation = allocate(shape, &request, &mut writer);
        self.coded_end = allocation.coded_end;
        write_fine(&mut range, shape, &allocation, wanted, &mut self.sent);
        let settings = Settings {
            shape,
            allocation: &allocation,
            blocks: if transient { 1 << shape.lm } else { 1 },
            spread: choices.spread,
            resolution: &resolution,
            total_bits: frame_bits - collapse_reserve,
        };
        write_shapes(&mut range, &settings, &spectrum.norms, &mut spectrum.spectra);
        if collapse_reserve > 0 {
            range.raw_bits(1, 1);
        }
        write_final(&mut range, shape, &allocation, &spectrum.wanted, &mut self.sent);
        if shape.channels == 1 {
            self.sent[1] = self.sent[0];
        }
        let final_range = range.final_range();
        Some(Frame { data: range.finish()?, final_range })
    }

    /// The coarse energies, predicted from the last frame or not, whichever takes
    /// fewer bits.
    fn write_energies(&mut self, range: &mut RangeEncoder, shape: Shape, wanted: &Energies) {
        if range.tell() + 3 > range.total_bits() {
            write_coarse(range, shape, false, wanted, &mut self.sent);
            return;
        }
        let attempt = |intra: bool| {
            let mut range = range.clone();
            let mut energies = self.sent;
            range.bit(intra, 3);
            let missed = write_coarse(&mut range, shape, intra, wanted, &mut energies);
            (missed + range.tell_frac() as f32 / 64.0, range, energies)
        };
        let (predicted, intra) = (attempt(false), attempt(true));
        let best = if intra.0 < predicted.0 { intra } else { predicted };
        (_, *range, self.sent) = best;
    }
}

/// The pitch filter's settings, as `read_comb` takes them.
fn write_comb(range: &mut RangeEncoder, comb: Comb) {
    let on = comb != Comb::OFF;
    range.bit(on, 1);
    if !on {
        return;
    }
    let period = comb.period as u32 + 1;
    let octave = period.ilog2() - 4;
    range.uniform(octave, 6);
    range.raw_bits(period - (16 << octave), 4 + octave);
    range.raw_bits((comb.gain / pitch::GAIN_STEP).round() as u32 - 1, 3);
    if range.tell() + 2 <= range.total_bits() {
        range.symbol(comb.tap_set, &TAP_SET, 2);
    }
}

/// How much the pulses are spread out (section 5.3.7): the more the energy of the
/// wider bands sits in a few places, the less, so that the noise of a tone stays
/// near the tone.
fn spread_for(resolution: &Flags, shape: Shape) -> Spread {
    let wide = (shape.start..shape.end)
        .filter(|&band| (BAND_EDGES[band + 1] - BAND_EDGES[band]) << shape.lm >= 8);
    let (mut sum, mut count) = (0.0, 0.0);
    for band in wide {
        sum += resolution.spread[band];
        count += 1.0;
    }
    // Noise has 2/pi, a single line 1 / bins.
    if sum < 0.4 * count {
        Spread::Light
    } else {
        Spread::Normal
    }
}

/// Makes the allocation's choices and writes them.
pub(super) struct AllocationWriter<'a, R> {
    pub(super) range: &'a mut R,
    pub(super) shape: Shape,
    /// Where the last frame's coded bands ended.
    pub(super) last_end: usize,
    pub(super) intensity: usize,
    pub(super) dual_stereo: bool,
}

impl<R: range::Choices> AllocationChoices for AllocationWriter<'_, R> {
    /// A band is worth coding from half a bit per bin. The last frame's bands stay
    /// a little longer, so that the end does not go up and down all the time.
    fn stop_at(&mut self, band: usize, bits: i32) -> bool {
        let bins = ((BAND_EDGES[band + 1] - BAND_EDGES[band]) << self.shape.lm) as i32;
        let needed = if band < self.last_end { 7 } else { 9 };
        let stop = bits > (needed * bins * BIT) >> 4;
        self.range.bit(stop, 1);
        stop
    }

    fn intensity(&mut self, start: usize, coded_end: usize) -> usize {
        let band = self.intensity.clamp(start, coded_end);
        self.range.uniform((band - start) as u32, (coded_end + 1 - start) as u32);
        band
    }

    fn dual_stereo(&mut self) -> bool {
        self.range.bit(self.dual_stereo, 1);
        self.dual_stereo
    }
}

/// Writes which bands change their time-frequency resolution. Returns by how much.
fn write_resolution(
    range: &mut RangeEncoder,
    shape: Shape,
    transient: bool,
    wanted: &Flags,
) -> [i32; BANDS] {
    let table = &RESOLUTION[shape.lm][usize::from(transient)];
    let mut budget = range.total_bits();
    let mut cost = if transient { 2 } else { 4 };
    let select_reserved = shape.lm > 0 && range.tell() + cost < budget;
    budget -= i32::from(select_reserved);
    let mut flags = wanted.flags;
    let mut current = false;
    let mut any = false;
    for flag in &mut flags[shape.start..shape.end] {
        if range.tell() + cost <= budget {
            range.bit(*flag != current, cost as u32);
            current = *flag;
            any |= current;
        }
        *flag = current;
        cost = if transient { 4 } else { 5 };
    }
    let column = usize::from(any);
    let mut select = false;
    if select_reserved && table[0][column] != table[1][column] {
        select = wanted.select;
        range.bit(select, 1);
    }
    flags.map(|flag| i32::from(table[usize::from(select)][usize::from(flag)]))
}

/// One step of a band's boost.
pub(super) fn boost_step(shape: Shape, band: usize) -> i32 {
    let width = BAND_EDGES[band + 1] - BAND_EDGES[band];
    let bins = ((shape.channels * width) << shape.lm) as i32;
    (bins * BIT).min(bins.max(6 * BIT))
}

/// Writes the extra bits for single bands, `wanted` steps of them as far as there
/// is room. Returns them and their sum.
pub(super) fn write_boosts<R: range::Choices>(
    range: &mut R,
    shape: Shape,
    caps: &[i32; BANDS],
    wanted: &[i32; BANDS],
) -> ([i32; BANDS], i32) {
    let frame_bits = range.total_bits() * BIT;
    let mut boosts = [0; BANDS];
    let mut sum = 0;
    let mut first_cost = 6;
    for band in shape.start..shape.end {
        let step = boost_step(shape, band);
        let mut cost = first_cost;
        let mut steps = 0;
        // Whole bits are quicker to count, and mostly enough to know.
        let fits = |range: &R, cost: i32, sum: i32| {
            let room = frame_bits - sum - cost * BIT;
            range.tell() * BIT < room || range.tell_frac() < room
        };
        while fits(range, cost, sum) && boosts[band] < caps[band] {
            let more = steps < wanted[band];
            range.bit(more, cost as u32);
            if !more {
                break;
            }
            steps += 1;
            boosts[band] += step;
            sum += step;
            cost = 1;
        }
        if boosts[band] > 0 {
            first_cost = (first_cost - 1).max(2);
        }
    }
    (boosts, sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::read_boosts;
    use crate::codec::opus::range::RangeDecoder;

    /// The decoder must stop looking for boosts where the encoder stops writing them,
    /// also in frames that they fill to the last bit.
    #[test]
    fn the_decoder_reads_the_boosts() {
        let mut seed = 7u32;
        let mut next = |count: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % count
        };
        for round in 0..2000 {
            let shape = Shape { start: 0, end: BANDS, lm: round % 4, channels: 1 + round / 4 % 2 };
            let caps = band_caps(shape);
            let bytes = 2 + next(60) as usize;
            let mut range = RangeEncoder::new(bytes);
            // Something before them, so that they do not begin at a whole bit.
            let before = next(200);
            range.uniform(before, 201);
            let wanted = std::array::from_fn(|_| next(3) as i32 * next(3) as i32);
            let written = write_boosts(&mut range, shape, &caps, &wanted);
            let tell = range.tell_frac();
            let data = range.finish().unwrap();
            let mut range = RangeDecoder::new(&data);
            assert_eq!(range.uniform(201), before);
            let read = read_boosts(&mut range, shape, &caps, (bytes * 8) as i32 * BIT);
            assert_eq!(read, written, "{round}");
            assert_eq!(range.tell_frac() as i32, tell, "{round}");
        }
    }
}
