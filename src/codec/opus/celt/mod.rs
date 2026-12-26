//! The CELT layer (RFC 6716, section 4.3): an MDCT codec whose bands keep their
//! energy, whatever happens to their shape.
//!
//! The parts an encoder would share are `allocation`, `mdct`, `pvq` (the counts)
//! and `tables`.

pub(crate) mod allocation;
pub(crate) mod bands;
pub(crate) mod energy;
mod loss;
pub(crate) mod mdct;
pub(crate) mod postfilter;
pub(crate) mod pvq;
pub(crate) mod tables;

pub(crate) use mdct::WINDOW;

use super::range::{RangeDecoder, FRAC_BITS};
use allocation::Request;
use bands::{Folding, Settings};
use energy::Energies;
use loss::Prediction;
use mdct::{Workspace, OVERLAP};
use postfilter::{Comb, MIN_PERIOD};
use pvq::Spread;
use tables::BAND_EDGES;

/// Bands of a frame that covers up to 20 kHz.
pub(crate) const BANDS: usize = 21;
/// Samples per channel in the longest frame, 20 ms.
pub(crate) const MAX_FRAME: usize = 960;
/// The first band CELT codes in a hybrid frame: 8 kHz.
pub(crate) const HYBRID_START: usize = 17;

/// Samples of output kept: what the post-filter and the loss concealment look
/// back at, and the longest frame.
const HISTORY: usize = 2048;
/// Samples are worked out at this scale: full scale is 32768.
pub(crate) const FULL_SCALE: f32 = 32768.0;
/// Section 4.3.7.2: the de-emphasis filter's coefficient.
pub(crate) const DEEMPHASIS: f32 = 0.850_006_1;

/// One bit, in 1/8 bits.
pub(crate) const BIT: i32 = 1 << FRAC_BITS;

/// The adaptation of the time-frequency resolution (tables 60 to 63): by `lm`,
/// then transient, `tf_select` and the band's own flag.
pub(crate) static RESOLUTION: [[[[i8; 2]; 2]; 2]; 4] = [
    [[[0, -1], [0, -1]], [[0, -1], [0, -1]]],
    [[[0, -1], [0, -2]], [[1, 0], [1, -1]]],
    [[[0, -2], [0, -3]], [[2, 0], [1, -1]]],
    [[[0, -2], [0, -3]], [[3, 0], [1, -1]]],
];

/// Table 58, for `RangeDecoder::symbol`.
pub(crate) const TRIM: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];
/// Table 56's spread, and the post-filter's tap set.
pub(crate) const SPREAD: [u8; 4] = [25, 23, 2, 0];
pub(crate) const TAP_SET: [u8; 3] = [2, 1, 0];

/// What a frame's band loops run over.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) start: usize,
    pub(crate) end: usize,
    /// Log2 of the frame's size in blocks of 2.5 ms.
    pub(crate) lm: usize,
    /// Channels in the stream, whatever is played.
    pub(crate) channels: usize,
}

/// The energies of earlier frames.
#[derive(Clone)]
struct EnergyHistory {
    /// The last frame's.
    last: Energies,
    /// The last two frames' that were not transient, or less.
    steady: [Energies; 2],
    /// The background noise: rises slowly.
    background: Energies,
}

/// The state of a CELT decoder for one stream.
pub(crate) struct CeltDecoder {
    /// Channels in the output.
    channels: usize,
    history: EnergyHistory,
    /// The random seed, which is the range decoder's state after the last frame.
    seed: u32,
    /// The post-filter of the last frame, and that of the frame before it.
    comb: Comb,
    old_comb: Comb,
    /// The last output before de-emphasis, by channel, newest last.
    output: [[f32; HISTORY]; 2],
    /// The end of the last block, which overlaps the next.
    tails: [[f32; OVERLAP]; 2],
    /// The de-emphasis filter's memory.
    emphasis: [f32; 2],
    /// Frames lost since the last good one, and how they are made up.
    lost: u32,
    prediction: Prediction,
    // Working memory, with nothing to keep from frame to frame.
    spectra: [[f32; MAX_FRAME]; 2],
    folding: Folding,
    work: Workspace,
}

impl CeltDecoder {
    pub(crate) fn new(channels: usize) -> Self {
        let mut decoder = CeltDecoder {
            channels,
            history: EnergyHistory {
                last: [[0.0; BANDS]; 2],
                steady: [[[energy::SILENCE; BANDS]; 2]; 2],
                background: [[0.0; BANDS]; 2],
            },
            seed: 0,
            comb: Comb::OFF,
            old_comb: Comb::OFF,
            output: [[0.0; HISTORY]; 2],
            tails: [[0.0; OVERLAP]; 2],
            emphasis: [0.0; 2],
            lost: 0,
            prediction: Prediction::new(),
            spectra: [[0.0; MAX_FRAME]; 2],
            folding: Folding::new(),
            work: Workspace::new(),
        };
        decoder.reset();
        decoder
    }

    /// Back to the state before the first frame.
    pub(crate) fn reset(&mut self) {
        self.history = EnergyHistory {
            last: [[0.0; BANDS]; 2],
            steady: [[[energy::SILENCE; BANDS]; 2]; 2],
            background: [[0.0; BANDS]; 2],
        };
        self.seed = 0;
        self.comb = Comb::OFF;
        self.old_comb = Comb::OFF;
        self.output = [[0.0; HISTORY]; 2];
        self.tails = [[0.0; OVERLAP]; 2];
        self.emphasis = [0.0; 2];
        self.lost = 0;
        self.prediction = Prediction::new();
    }

    /// Decodes one frame of `120 << lm` samples and adds it to `out`, one slice
    /// per channel, full scale 1.0. `range` may already have read a SILK frame.
    ///
    /// Returns false, having made up the frame as if it were lost, if the frame
    /// is damaged: it needs more bits than it has.
    pub(crate) fn decode(
        &mut self,
        range: &mut RangeDecoder,
        shape: Shape,
        out: &mut [&mut [f32]],
    ) -> bool {
        let saved = self.history.clone();
        let Shape { start, lm, channels, .. } = shape;
        let size = OVERLAP << lm;
        let total_bits = range.len() as i32 * 8;

        // A stereo frame's energies predict a mono one's: the louder channel.
        if channels == 1 {
            let [left, right] = &mut self.history.last;
            for (a, &b) in left.iter_mut().zip(right.iter()) {
                *a = a.max(b);
            }
        }

        let tell = range.tell() as i32;
        let silent = tell >= total_bits || (tell == 1 && range.bit(15));
        if silent {
            range.use_all();
        }

        let mut comb = Comb::OFF;
        if start == 0 && range.tell() as i32 + 16 <= total_bits && range.bit(1) {
            comb = read_comb(range, total_bits);
        }
        let mut flag = |allowed: bool| {
            allowed && range.tell() as i32 + 3 <= total_bits && range.bit(3)
        };
        let transient = flag(lm > 0);
        let intra = flag(true);
        let blocks = if transient { 1 << lm } else { 1 };

        energy::read_coarse(range, shape, intra, &mut self.history.last);
        let resolution = read_resolution(range, shape, transient);
        let spread = if range.tell() as i32 + 4 <= total_bits {
            Spread::ALL[range.symbol(&SPREAD, 5)]
        } else {
            Spread::Normal
        };

        // Bit allocation. From here on, amounts are in 1/8 bit.
        let caps = allocation::band_caps(shape);
        let frame_bits = total_bits * BIT;
        let (boosts, boosted_bits) = read_boosts(range, shape, &caps, frame_bits);
        let trim = if range.tell_frac() as i32 + 6 * BIT <= frame_bits - boosted_bits {
            range.symbol(&TRIM, 7) as i32
        } else {
            5
        };
        let mut left = frame_bits - range.tell_frac() as i32 - 1;
        let collapse_reserve = if transient && lm >= 2 && left >= (lm as i32 + 2) * BIT {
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
        let allocation = allocation::allocate(shape, &request, range);
        energy::read_fine(range, shape, &allocation, &mut self.history.last);

        let settings = Settings {
            shape,
            allocation: &allocation,
            blocks,
            spread,
            resolution: &resolution,
            total_bits: frame_bits - collapse_reserve,
        };
        let masks = bands::read_shapes(
            range,
            &settings,
            &mut self.seed,
            &mut self.folding,
            &mut self.spectra,
        );
        let fill_collapsed = collapse_reserve > 0 && range.raw_bits(1) == 1;
        let bits_left = total_bits - range.tell() as i32;
        energy::read_final(range, shape, &allocation, bits_left, &mut self.history.last);
        if range.tell() as i32 > total_bits {
            // Damaged. The energies may be anything, and would reach far into the
            // frames to come.
            self.history = saved;
            self.conceal(shape.start, shape.end, size, out);
            return false;
        }
        if fill_collapsed {
            bands::fill_collapsed(
                shape,
                &allocation,
                &masks,
                &self.history.last,
                &self.history.steady[0],
                &self.history.steady[1],
                self.seed,
                &mut self.spectra,
            );
        }

        if silent {
            self.history.last[..channels].fill([energy::SILENCE; BANDS]);
            self.spectra[0][..size].fill(0.0);
            self.spectra[1][..size].fill(0.0);
        } else {
            for channel in 0..channels {
                let energies = self.history.last[channel];
                scale_bands(&mut self.spectra[channel][..size], shape, &energies);
            }
            self.match_channels(channels, size);
        }

        self.synthesise(size, blocks);
        self.filter_pitch(size, comb);
        self.update_energies(shape, transient);
        self.seed = range.final_range();
        self.lost = 0;
        self.play(size, out);
        true
    }

    /// Makes up a frame of `size` samples that was lost, and adds it to `out`.
    pub(crate) fn conceal(
        &mut self,
        start: usize,
        end: usize,
        size: usize,
        out: &mut [&mut [f32]],
    ) {
        self.predict(start, end, size);
        self.lost += 1;
        self.play(size, out);
    }

    /// Makes the spectra fit the output: a mono stream plays on both channels,
    /// and a stereo one becomes the average on a single one.
    fn match_channels(&mut self, coded: usize, size: usize) {
        let [left, right] = &mut self.spectra;
        match (coded, self.channels) {
            (1, 2) => right[..size].copy_from_slice(&left[..size]),
            (2, 1) => {
                for (a, &b) in left[..size].iter_mut().zip(right.iter()) {
                    *a = 0.5 * (*a + b);
                }
            }
            _ => {}
        }
    }

    /// Turns the spectra into the newest `size` samples of `output`.
    fn synthesise(&mut self, size: usize, blocks: usize) {
        for channel in 0..self.channels {
            let output = &mut self.output[channel];
            output.copy_within(size.., 0);
            let new = &mut output[HISTORY - size..];
            for (block, out) in new.chunks_exact_mut(size / blocks).enumerate() {
                let coefficients = &self.spectra[channel][block..size];
                let tail = &mut self.tails[channel];
                mdct::inverse(&mut self.work, coefficients, blocks, out, tail);
            }
        }
    }

    /// The post-filter belongs to the frame that sent it, but changes 2.5 ms
    /// late: its first block overlaps the frame before.
    fn filter_pitch(&mut self, size: usize, comb: Comb) {
        for output in &mut self.output[..self.channels] {
            let start = HISTORY - size;
            postfilter::filter(&mut output[..start + OVERLAP], start, self.old_comb, self.comb);
            if size > OVERLAP {
                postfilter::filter(output, start + OVERLAP, self.comb, comb);
            }
        }
        self.old_comb = if size > OVERLAP { comb } else { self.comb };
        self.comb = comb;
    }

    fn update_energies(&mut self, shape: Shape, transient: bool) {
        let EnergyHistory { last, steady, background } = &mut self.history;
        if shape.channels == 1 {
            last[1] = last[0];
        }
        let coded = shape.start..shape.end;
        let rise = 0.001 * (1 << shape.lm) as f32;
        for channel in 0..2 {
            for band in 0..BANDS {
                let energy = last[channel][band];
                if transient {
                    let steady = &mut steady[0][channel][band];
                    *steady = steady.min(energy);
                } else {
                    steady[1][channel][band] = steady[0][channel][band];
                    steady[0][channel][band] = energy;
                    let background = &mut background[channel][band];
                    *background = (*background + rise).min(energy);
                }
                if !coded.contains(&band) {
                    last[channel][band] = 0.0;
                    steady[0][channel][band] = energy::SILENCE;
                    steady[1][channel][band] = energy::SILENCE;
                }
            }
        }
    }

    /// De-emphasis (section 4.3.7.2) of the newest `size` samples.
    fn play(&mut self, size: usize, out: &mut [&mut [f32]]) {
        for (channel, out) in out.iter_mut().enumerate().take(self.channels) {
            let mut memory = self.emphasis[channel];
            let new = &self.output[channel][HISTORY - size..];
            for (value, &sample) in out.iter_mut().zip(new) {
                let sample = sample + memory;
                memory = DEEMPHASIS * sample;
                *value += sample * (1.0 / FULL_SCALE);
            }
            // Don't let silence run on in numbers too small to be fast.
            self.emphasis[channel] = if memory.abs() < 1e-15 { 0.0 } else { memory };
        }
    }
}

/// Section 4.3.7.1: the post-filter's settings.
fn read_comb(range: &mut RangeDecoder, total_bits: i32) -> Comb {
    let octave = range.uniform(6);
    let period = (16 << octave) + range.raw_bits(4 + octave) - 1;
    let gain = range.raw_bits(3) + 1;
    let tap_set = if range.tell() as i32 + 2 <= total_bits {
        range.symbol(&TAP_SET, 2)
    } else {
        0
    };
    Comb {
        period: (period as usize).max(MIN_PERIOD),
        gain: 0.09375 * gain as f32,
        tap_set,
    }
}

/// Section 4.3.1: each band's change of time-frequency resolution.
fn read_resolution(range: &mut RangeDecoder, shape: Shape, transient: bool) -> [i32; BANDS] {
    let table = &RESOLUTION[shape.lm][usize::from(transient)];
    let mut budget = range.len() as i32 * 8;
    let mut cost = if transient { 2 } else { 4 };
    let select_reserved = shape.lm > 0 && range.tell() as i32 + cost < budget;
    budget -= i32::from(select_reserved);
    let mut flags = [false; BANDS];
    let mut current = false;
    let mut any = false;
    for flag in &mut flags[shape.start..shape.end] {
        // Each flag says whether it differs from the one before.
        if range.tell() as i32 + cost <= budget {
            current ^= range.bit(cost as u32);
            any |= current;
        }
        *flag = current;
        cost = if transient { 4 } else { 5 };
    }
    // The other table is only a choice if it would make a difference.
    let column = usize::from(any);
    let select =
        select_reserved && table[0][column] != table[1][column] && range.bit(1);
    flags.map(|flag| i32::from(table[usize::from(select)][usize::from(flag)]))
}

/// Section 4.3.3: extra bits for single bands. Returns them, and their sum.
fn read_boosts(
    range: &mut RangeDecoder,
    shape: Shape,
    caps: &[i32; BANDS],
    frame_bits: i32,
) -> ([i32; BANDS], i32) {
    let mut boosts = [0; BANDS];
    let mut sum = 0;
    let mut first_cost = 6;
    for band in shape.start..shape.end {
        let bins = (BAND_EDGES[band + 1] - BAND_EDGES[band]) << shape.lm;
        let bins = (shape.channels * bins) as i32;
        // Each step is 1/8 bit per bin but at least 6 bits, or for the narrowest
        // bands one bit per bin.
        let step = (bins * BIT).min(bins.max(6 * BIT));
        let mut cost = first_cost;
        while range.tell_frac() as i32 + cost * BIT < frame_bits - sum
            && boosts[band] < caps[band]
            && range.bit(cost as u32)
        {
            boosts[band] += step;
            sum += step;
            cost = 1;
        }
        // Once a band is boosted, the next one is more likely to be.
        if boosts[band] > 0 {
            first_cost = (first_cost - 1).max(2);
        }
    }
    (boosts, sum)
}

/// Gives each band its energy, and clears the bins outside the coded bands.
fn scale_bands(spectrum: &mut [f32], shape: Shape, energies: &[f32; BANDS]) {
    spectrum[..BAND_EDGES[shape.start] << shape.lm].fill(0.0);
    for band in shape.start..shape.end {
        let gain = energy::amplitude(band, energies[band]);
        for value in &mut spectrum[BAND_EDGES[band] << shape.lm..BAND_EDGES[band + 1] << shape.lm]
        {
            *value *= gain;
        }
    }
    spectrum[BAND_EDGES[shape.end] << shape.lm..].fill(0.0);
}
