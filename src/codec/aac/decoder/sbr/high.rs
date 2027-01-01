//! Making the high band of one channel: copies of the low band with less of its
//! tones (ISO/IEC 14496-3, subpart 4, section 4.6.18.6), brought to the levels of
//! the envelopes, with noise and sines added (section 4.6.18.7).
//!
//! The formulas are those of ETSI TS 103 190-1, section 5.7.6.4, which are open to
//! everybody, where the two agree. The corrigendum ISO/IEC 14496-3:2001/Amd 1/Cor 1
//! has the others.

use super::bands::{Tables, BANDS};
use super::payload::{ChannelData, Grid, Header, MAX_ENVELOPES, MAX_GROUPS, MAX_NOISE};
use super::qmf::{LowSlot, Slot};
use super::tables::NOISE;
use super::{LOW_SLOTS, OVERLAP};
use crate::avx2::{self, Kernel};

/// Slots that the inverse filter looks back, `t_HFAdj`.
pub(crate) const BACK: usize = 2;
/// Slots that smoothed gains reach back.
const SMOOTHED: usize = 4;

/// A value for each band of the high band, from its first one on.
type Bands = [f32; BANDS];

/// The levels of a channel in the scale of the filter bank.
pub(crate) struct Levels {
    pub envelopes: [[f32; MAX_GROUPS]; MAX_ENVELOPES],
    pub noise: [[f32; MAX_NOISE]; 2],
}

/// Turns coded levels into energies, and those of noise into shares of them.
pub(crate) fn dequantise(channels: &[ChannelData], coupled: bool) -> Vec<Levels> {
    // 64 for one square of a value of the filter bank with full scale.
    let level = |coded: u8, coarse: bool| {
        64.0 * f32::exp2(f32::from(coded) * if coarse { 1.0 } else { 0.5 })
    };
    let noise = |coded: u8| f32::exp2(6.0 - f32::from(coded));
    let mut levels: Vec<Levels> = channels
        .iter()
        .map(|channel| Levels {
            envelopes: channel.levels.map(|row| row.map(|coded| level(coded, channel.coarse))),
            noise: channel.noise.map(|row| row.map(noise)),
        })
        .collect();
    if let ([sum, balance], true) = (levels.as_mut_slice(), coupled) {
        // The balance is a power of two around 12 steps of 3 dB, counted twice for
        // each step, for the first channel over the second.
        let split = |sum: &mut f32, other: &mut f32, balance: f32| {
            let both = 2.0 * *sum;
            *sum = both / (1.0 + f32::exp2(12.0 - balance));
            *other = both / (1.0 + f32::exp2(balance - 12.0));
        };
        let steps = if channels[1].coarse { 1.0 } else { 0.5 };
        for (envelope, coded) in channels[1].levels.iter().enumerate() {
            for (group, &coded) in coded.iter().enumerate() {
                let (sum, other) =
                    (&mut sum.envelopes[envelope][group], &mut balance.envelopes[envelope][group]);
                split(sum, other, f32::from(coded) * steps);
            }
        }
        for (floor, coded) in channels[1].noise.iter().enumerate() {
            for (group, &coded) in coded.iter().enumerate() {
                split(&mut sum.noise[floor][group], &mut balance.noise[floor][group], coded.into());
            }
        }
    }
    levels
}

/// The noise as rows of real and of imaginary parts, a row longer than it is, so
/// that a slot can start anywhere.
static NOISE_ROWS: [[f32; 512 + BANDS]; 2] = {
    let mut rows = [[0.0; 512 + BANDS]; 2];
    let mut i = 0;
    while i < 512 + BANDS {
        rows[0][i] = NOISE[2 * (i % 512)];
        rows[1][i] = NOISE[2 * (i % 512) + 1];
        i += 1;
    }
    rows
};

/// What one channel keeps between frames.
#[derive(Clone)]
pub(crate) struct HighBand {
    /// `bwArray` and `bs_invf_mode` of the frame before.
    chirps: [f32; MAX_NOISE],
    filters: [u8; MAX_NOISE],
    /// Gains and noise levels of the last slots, oldest first from `next` on.
    recent: [[Bands; 2]; SMOOTHED],
    next: usize,
    /// Whether `recent` holds something.
    started: bool,
    noise_index: usize,
    sine_index: usize,
    /// The bands that had a sine at the end of the frame before, counted from the
    /// start of the high band, also when that has moved since.
    sines: [bool; BANDS],
    /// Whether the frame before ended with a transient, that is in this one.
    transient: bool,
}

/// Gains of an envelope in each band.
struct Gains {
    /// Of the copied low band, and of the noise.
    level: [Bands; 2],
    /// Amplitudes of sines.
    sines: Bands,
    has_sines: bool,
}

impl HighBand {
    pub(crate) fn new() -> HighBand {
        HighBand {
            chirps: [0.0; MAX_NOISE],
            filters: [0; MAX_NOISE],
            recent: [[[0.0; BANDS]; 2]; SMOOTHED],
            next: 0,
            started: false,
            noise_index: 0,
            sine_index: 0,
            sines: [false; BANDS],
            transient: false,
        }
    }

    /// The filters of a coupled pair come from the first channel. That goes for
    /// those that this frame does not have as well, and shows once a later header
    /// has more noise bands.
    pub(crate) fn share_filters(&mut self, first: &HighBand) {
        self.filters = first.filters;
    }

    /// The bands mean something else from now on.
    pub(crate) fn reset(&mut self) {
        self.started = false;
        self.noise_index = 0;
    }

    /// Writes the high band into `out`, for the slots that the grid covers. `out` is
    /// [`OVERLAP`] slots longer than a frame, and `low` starts [`BACK`] slots before it.
    pub(crate) fn run(
        &mut self,
        header: &Header,
        tables: &Tables,
        data: &ChannelData,
        levels: &Levels,
        low: &[LowSlot; LOW_SLOTS],
        out: &mut [Slot],
    ) {
        let slots = out.len() - OVERLAP;
        let grid = &data.grid;
        let first = tables.first();
        let width = tables.end() - first;
        self.next_chirps(&data.filters, tables.noise.len() - 1);
        let borders = [grid.borders[0], grid.borders[grid.envelopes()]].map(|b| 2 * usize::from(b));
        let mut high = [[[0.0; BANDS]; 2]; LOW_SLOTS];
        let filter = self.filter(tables, low, slots);
        avx2::run(Copy { tables, filter: &filter, low, borders, high: &mut high });

        let sines = self.place_sines(tables, data);
        for (envelope, sines) in sines[..grid.envelopes()].iter().enumerate() {
            let from = 2 * usize::from(grid.borders[envelope]);
            let to = 2 * usize::from(grid.borders[envelope + 1]);
            // Where a transient starts there is no noise, and nothing is smoothed.
            let sudden =
                grid.transient == Some(envelope) || (self.transient && envelope == 0);
            let gains = self.gains(
                header, tables, data, levels, envelope, sines, sudden, &high[from..to],
            );
            if !self.started {
                self.recent = [gains.level; SMOOTHED];
                self.started = true;
            }
            let adjust = Adjust {
                gains: &gains,
                high: &high[from..to],
                out: &mut out[from..to],
                first,
                width,
                noise_index: self.noise_index,
                sine_index: self.sine_index,
            };
            if header.smooth && !sudden {
                avx2::run(Smooth { adjust, recent: &mut self.recent, next: &mut self.next });
            } else {
                avx2::run(Steady { adjust, with_noise: !sudden });
                for _ in 0..(to - from).min(SMOOTHED) {
                    self.recent[self.next] = gains.level;
                    self.next = (self.next + 1) % SMOOTHED;
                }
            }
            self.noise_index = (self.noise_index + (to - from) * width) % 512;
            self.sine_index = (self.sine_index + to - from) % 4;
        }
        self.sines = sines[grid.envelopes() - 1];
        self.transient = grid.transient == Some(grid.envelopes());
    }

    /// How much of its tones the copied band loses, `bwArray`, for each noise band.
    /// Those that the frame does not have keep what they had, for the next header.
    fn next_chirps(&mut self, filters: &[u8; MAX_NOISE], count: usize) {
        let kept = self.filters.iter_mut().zip(&mut self.chirps);
        for ((before, chirp), &now) in kept.zip(filters).take(count) {
            let target = match now {
                0 if *before == 1 => 0.6,
                0 => 0.0,
                1 if *before == 0 => 0.6,
                1 => 0.75,
                2 => 0.9,
                _ => 0.98,
            };
            let old = *chirp;
            let new = if target < old {
                0.75 * target + 0.25 * old
            } else {
                0.90625 * target + 0.09375 * old
            };
            *chirp = if new < 0.015625 { 0.0 } else { new.min(0.99609375) };
            *before = now;
        }
    }

    /// The inverse filter of every band of the high band: two complex factors for
    /// the slots before.
    fn filter(&self, tables: &Tables, low: &[LowSlot; LOW_SLOTS], slots: usize) -> [[Bands; 2]; 2] {
        let mut filter = [[[0.0; BANDS]; 2]; 2];
        if self.chirps.iter().all(|&chirp| chirp == 0.0) {
            return filter;
        }
        let prediction = avx2::run(Predict { low, slots });
        let first = tables.first();
        for patch in &tables.patches {
            for i in 0..patch.count {
                let band = patch.to + i;
                let group = tables.noise[1..].iter().position(|&end| usize::from(end) > band);
                let chirp = self.chirps[group.unwrap_or(0)];
                for part in 0..2 {
                    filter[0][part][band - first] = chirp * prediction[0][part][patch.from + i];
                    filter[1][part][band - first] =
                        chirp * chirp * prediction[1][part][patch.from + i];
                }
            }
        }
        filter
    }

    /// The bands that have a sine in each envelope. A new one starts with the
    /// transient, one that was there before goes on.
    fn place_sines(&self, tables: &Tables, data: &ChannelData) -> [[bool; BANDS]; MAX_ENVELOPES] {
        let first = tables.first();
        let mut sines = [[false; BANDS]; MAX_ENVELOPES];
        for (group, &sine) in tables.fine.windows(2).zip(&data.sines) {
            let band = (usize::from(group[0]) + usize::from(group[1])) / 2;
            for (envelope, sines) in sines[..data.grid.envelopes()].iter_mut().enumerate() {
                let started = data.grid.transient.is_none_or(|transient| envelope >= transient);
                sines[band - first] = sine && (started || self.sines[band - first]);
            }
        }
        sines
    }

    /// Section 4.6.18.7.5. `sudden` says that a transient starts in this envelope,
    /// or right before it.
    #[allow(clippy::too_many_arguments)]
    fn gains(
        &self,
        header: &Header,
        tables: &Tables,
        data: &ChannelData,
        levels: &Levels,
        envelope: usize,
        sines: &[bool; BANDS],
        sudden: bool,
        high: &[Slot],
    ) -> Gains {
        let grid = &data.grid;
        let first = tables.first();
        let width = tables.end() - first;
        let groups = tables.groups(grid.fine[envelope]);
        let mut energy = avx2::run(Energy { slots: high });
        let mut wanted = [0.0; BANDS];
        let mut has_sine = [false; BANDS];
        for (group, &level) in groups.windows(2).zip(&levels.envelopes[envelope]) {
            let group = usize::from(group[0]) - first..usize::from(group[1]) - first;
            wanted[group.clone()].fill(level);
            has_sine[group.clone()].fill(sines[group.clone()].contains(&true));
            if !header.each_band {
                let mean = energy[group.clone()].iter().sum::<f32>() / group.len() as f32;
                energy[group].fill(mean);
            }
        }
        let floor = usize::from(
            grid.floors() == 2 && grid.borders[envelope] >= grid.noise_borders[1],
        );
        let mut noise = [0.0; BANDS];
        for (group, &level) in tables.noise.windows(2).zip(&levels.noise[floor]) {
            noise[usize::from(group[0]) - first..usize::from(group[1]) - first].fill(level);
        }

        let mut gains = Gains {
            level: [[0.0; BANDS]; 2],
            sines: [0.0; BANDS],
            has_sines: sines[..width].contains(&true),
        };
        let [gain, noise_level] = &mut gains.level;
        for band in 0..width {
            let share = wanted[band] / (1.0 + noise[band]);
            noise_level[band] = (share * noise[band]).sqrt();
            gains.sines[band] = if sines[band] { share.sqrt() } else { 0.0 };
            let left = if has_sine[band] {
                share * noise[band]
            } else if sudden {
                wanted[band]
            } else {
                share
            };
            gain[band] = (left / (1.0 + energy[band])).sqrt();
        }

        // Where the low band is much softer than the envelope wants, the gain has a
        // limit, and all of the group gets louder for it.
        const NEVER_ZERO: f32 = 1e-12;
        let limit = [0.70795, 1.0, 1.41254, 1e10][usize::from(header.limiter_gains)];
        for group in tables.limiter.windows(2) {
            let group = usize::from(group[0]) - first..usize::from(group[1]) - first;
            let total = NEVER_ZERO + wanted[group.clone()].iter().sum::<f32>();
            let there = NEVER_ZERO + energy[group.clone()].iter().sum::<f32>();
            let most = ((total / there).sqrt() * limit).min(1e5);
            let mut reached = NEVER_ZERO;
            for band in group.clone() {
                if gain[band] > most {
                    noise_level[band] *= most / gain[band];
                    gain[band] = most;
                }
                reached += energy[band] * gain[band] * gain[band];
                if gains.sines[band] > 0.0 {
                    reached += gains.sines[band] * gains.sines[band];
                } else if !sudden {
                    reached += noise_level[band] * noise_level[band];
                }
            }
            let boost = (total / reached).sqrt().min(1.584_893_2);
            for band in group {
                gain[band] *= boost;
                noise_level[band] *= boost;
                gains.sines[band] *= boost;
            }
        }
        for band in usize::from(tables.limiter[tables.limiter.len() - 1]) - first..width {
            (gain[band], noise_level[band], gains.sines[band]) = (0.0, 0.0, 0.0);
        }
        gains
    }
}

/// The two factors that predict each slot of a low band best from the two before
/// it (section 4.6.18.6.2), with the opposite sign.
struct Predict<'a> {
    low: &'a [LowSlot; LOW_SLOTS],
    slots: usize,
}

impl Kernel for Predict<'_> {
    type Output = [[[f32; 32]; 2]; 2];

    #[inline(always)]
    fn run(self) -> Self::Output {
        let low = &self.low[..self.slots + 8];
        let last = low.len() - 1;
        // Sums of products of a slot and one a step or two later, without the
        // first and the last products, which belong to some of the sums only.
        let mut one = [[0.0; 32]; 2];
        let mut two = [[0.0; 32]; 2];
        let mut square = [0.0; 32];
        let product = |sum: &mut [[f32; 32]; 2], a: &LowSlot, b: &LowSlot| {
            for k in 0..32 {
                sum[0][k] += a[0][k] * b[0][k] + a[1][k] * b[1][k];
                sum[1][k] += a[1][k] * b[0][k] - a[0][k] * b[1][k];
            }
        };
        let add_square = |sum: &mut [f32; 32], a: &LowSlot| {
            for k in 0..32 {
                sum[k] += a[0][k] * a[0][k] + a[1][k] * a[1][k];
            }
        };
        for n in 2..=last {
            product(&mut two, &low[n], &low[n - 2]);
            if n < last {
                product(&mut one, &low[n], &low[n - 1]);
                add_square(&mut square, &low[n - 1]);
            }
        }
        // From here on, `ab` is the sum of slots a steps back times the conjugates
        // of those b steps back.
        let (mut p01, mut p12) = (one, one);
        product(&mut p01, &low[last], &low[last - 1]);
        product(&mut p12, &low[1], &low[0]);
        let (mut p11, mut p22) = (square, square);
        add_square(&mut p11, &low[last - 1]);
        // `square` starts with slot 1.
        add_square(&mut p22, &low[0]);
        let p02 = two;

        let mut factors = [[[0.0; 32]; 2]; 2];
        for k in 0..32 {
            let coupling = p12[0][k] * p12[0][k] + p12[1][k] * p12[1][k];
            let d = p22[k] * p11[k] - coupling / (1.0 + 1e-6);
            let re = p01[0][k] * p12[0][k] - p01[1][k] * p12[1][k] - p02[0][k] * p11[k];
            let im = p01[0][k] * p12[1][k] + p01[1][k] * p12[0][k] - p02[1][k] * p11[k];
            let second = if d == 0.0 { [0.0; 2] } else { [re / d, im / d] };
            let re = p01[0][k] + second[0] * p12[0][k] + second[1] * p12[1][k];
            let im = p01[1][k] + second[1] * p12[0][k] - second[0] * p12[1][k];
            let first = if p11[k] == 0.0 { [0.0; 2] } else { [-re / p11[k], -im / p11[k]] };
            let small = |z: [f32; 2]| z[0] * z[0] + z[1] * z[1] < 16.0;
            if small(first) && small(second) {
                for part in 0..2 {
                    factors[0][part][k] = first[part];
                    factors[1][part][k] = second[part];
                }
            }
        }
        factors
    }
}

/// Copies the patches, and filters them.
struct Copy<'a> {
    tables: &'a Tables,
    filter: &'a [[Bands; 2]; 2],
    low: &'a [LowSlot; LOW_SLOTS],
    borders: [usize; 2],
    high: &'a mut [Slot; LOW_SLOTS],
}

impl Kernel for Copy<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Copy { tables, filter: [one, two], low, borders: [from, to], high } = self;
        let first = tables.first();
        let mut sources = [[[0.0; BANDS]; 2]; LOW_SLOTS];
        for (source, low) in sources[from..to + BACK].iter_mut().zip(&low[from..to + BACK]) {
            for patch in &tables.patches {
                let place = patch.to - first;
                for part in 0..2 {
                    source[part][place..place + patch.count]
                        .copy_from_slice(&low[part][patch.from..patch.from + patch.count]);
                }
            }
        }
        for (source, high) in sources[from..to + BACK].windows(3).zip(&mut high[from..to]) {
            let [x2, x1, x0] = source else { unreachable!("windows have this size") };
            let [re, im] = high;
            for i in 0..BANDS {
                re[i] = x0[0][i] + one[0][i] * x1[0][i] - one[1][i] * x1[1][i]
                    + two[0][i] * x2[0][i] - two[1][i] * x2[1][i];
                im[i] = x0[1][i] + one[0][i] * x1[1][i] + one[1][i] * x1[0][i]
                    + two[0][i] * x2[1][i] + two[1][i] * x2[0][i];
            }
        }
    }
}

/// The mean of the squares in each band.
struct Energy<'a> {
    slots: &'a [Slot],
}

impl Kernel for Energy<'_> {
    type Output = Bands;

    #[inline(always)]
    fn run(self) -> Bands {
        let mut sum = [0.0; BANDS];
        for [re, im] in self.slots {
            for i in 0..BANDS {
                sum[i] += re[i] * re[i] + im[i] * im[i];
            }
        }
        sum.map(|sum| sum / self.slots.len() as f32)
    }
}

/// Applies gains to an envelope, and adds noise and sines.
struct Adjust<'a> {
    gains: &'a Gains,
    high: &'a [Slot],
    out: &'a mut [Slot],
    first: usize,
    width: usize,
    noise_index: usize,
    sine_index: usize,
}

impl Adjust<'_> {
    /// `levels` gives the gains of a slot.
    #[inline(always)]
    fn run<'b>(self, mut levels: impl FnMut(usize) -> &'b [Bands; 2]) {
        let Adjust { gains, high, out, first, width, noise_index, sine_index } = self;
        // The imaginary parts of sines change their sign from band to band.
        let turning: Bands = std::array::from_fn(|i| {
            if (first + i).is_multiple_of(2) {
                gains.sines[i]
            } else {
                -gains.sines[i]
            }
        });
        for (slot, (high, out)) in high.iter().zip(out).enumerate() {
            let [gain, noise] = levels(slot);
            let start = (noise_index + slot * width + 1) % 512;
            let turn = (sine_index + slot) % 4;
            let mut both = [[0.0; BANDS]; 2];
            for (part, both) in both.iter_mut().enumerate() {
                let Some(random) = NOISE_ROWS[part][start..].first_chunk::<BANDS>() else {
                    unreachable!("the rows are this much longer");
                };
                for i in 0..BANDS {
                    both[i] = high[part][i] * gain[i] + random[i] * noise[i];
                }
            }
            if gains.has_sines {
                let (row, sines) = match turn {
                    0 | 2 => (&mut both[0], &gains.sines),
                    _ => (&mut both[1], &turning),
                };
                let sign = if turn < 2 { 1.0 } else { -1.0 };
                for i in 0..BANDS {
                    row[i] += sign * sines[i];
                }
            }
            for (out, both) in out.iter_mut().zip(&both) {
                out[first..first + width].copy_from_slice(&both[..width]);
            }
        }
    }
}

/// [`Adjust`] with the same gains for all slots.
struct Steady<'a> {
    adjust: Adjust<'a>,
    with_noise: bool,
}

/// The levels of noise, but none where there is a sine.
#[inline(always)]
fn noise_beside_sines(noise: &Bands, sines: &Bands) -> Bands {
    std::array::from_fn(|i| if sines[i] == 0.0 { noise[i] } else { 0.0 })
}

impl Kernel for Steady<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let gains = self.adjust.gains;
        let mut levels = [gains.level[0], [0.0; BANDS]];
        if self.with_noise {
            levels[1] = noise_beside_sines(&gains.level[1], &gains.sines);
        }
        self.adjust.run(|_| &levels);
    }
}

/// [`Adjust`] with gains that are a mean of those of the last slots.
struct Smooth<'a> {
    adjust: Adjust<'a>,
    recent: &'a mut [[Bands; 2]; SMOOTHED],
    next: &'a mut usize,
}

impl Kernel for Smooth<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        /// `h_Smooth`, from the slot itself back.
        const WEIGHTS: [f32; SMOOTHED + 1] =
            [0.333_333_34, 0.301_502_84, 0.218_169_5, 0.115_163_83, 0.031_830_5];
        let Smooth { adjust, recent, next } = self;
        let gains = adjust.gains;
        let count = adjust.high.len();
        let mut levels = [[[0.0; BANDS]; 2]; LOW_SLOTS];
        for levels in &mut levels[..count] {
            for part in 0..2 {
                let now = &gains.level[part];
                let before: [Bands; SMOOTHED] =
                    std::array::from_fn(|age| recent[(*next + SMOOTHED - 1 - age) % SMOOTHED][part]);
                for i in 0..BANDS {
                    let mut sum = WEIGHTS[0] * now[i];
                    for age in 0..SMOOTHED {
                        sum += WEIGHTS[age + 1] * before[age][i];
                    }
                    levels[part][i] = sum;
                }
            }
            levels[1] = noise_beside_sines(&levels[1], &gains.sines);
            recent[*next] = gains.level;
            *next = (*next + 1) % SMOOTHED;
        }
        adjust.run(|slot| &levels[slot]);
    }
}

/// A grid says which slots of the filter bank its envelopes cover.
pub(crate) fn end_slot(grid: &Grid) -> usize {
    2 * usize::from(grid.borders[grid.envelopes()])
}
