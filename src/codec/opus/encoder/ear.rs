//! Which noise is heard: a small ear model, which says for every band how much a
//! unit of noise there weighs.
//!
//! After the ideas of ITU-R BS.1387 and of the literature behind it: energies on
//! the Bark scale spread to their neighbours, less to lower ones than to higher
//! ones; a sound hides noise some decibels below itself, and still does so for a
//! few milliseconds after it; and below the threshold of hearing nothing is heard.
//!
//! The spectrum it works from is the one that is sent, in slots of a few bins.

use std::sync::LazyLock;

use crate::codec::opus::celt::tables::BAND_EDGES;
use crate::codec::opus::celt::{Shape, BANDS, DEEMPHASIS, FULL_SCALE};

/// Slots that a band is divided into.
const PARTS: [usize; BANDS] = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4];
const SLOTS: usize = 60;
/// Full scale is taken to be this loud, in dB.
const LOUDEST: f32 = 92.0;

/// How a sound's effect falls off for higher and lower ones, in dB per Bark.
const UP: f32 = -10.0;
const DOWN: f32 = -27.0;

/// Views of the sound in which noise is judged: left, right, and what they have in
/// common and not.
const VIEWS: usize = 4;

/// What there is to know about a slot, for one frame size.
#[derive(Clone, Copy, Default)]
struct Slot {
    /// Its first bin and its bins.
    start: usize,
    size: usize,
    /// What turns energy in the pre-emphasised spectrum into energy at the ear.
    gain: f32,
    /// The threshold of hearing.
    quiet: f32,
    /// The part of the noise in the band that falls here, by its width in Bark.
    share: f32,
    /// How much of the energy in the slot below reaches this one, and of this one
    /// the slot below.
    up: f32,
    down: f32,
    /// How far below a sound noise is hidden by it.
    offset: f32,
    /// What is left of a sound's effect one frame later.
    keep: f32,
}

struct Slots {
    slots: [Slot; SLOTS],
    /// The first slot of each band.
    first: [usize; BANDS + 1],
}

static LAYOUTS: LazyLock<[Slots; 4]> = LazyLock::new(|| std::array::from_fn(Slots::new));

fn bark(hertz: f32) -> f32 {
    7.0 * (hertz / 650.0).asinh()
}

fn from_db(db: f32) -> f32 {
    10f32.powf(db / 10.0)
}

impl Slots {
    fn new(lm: usize) -> Self {
        let mut slots = [Slot::default(); SLOTS];
        let mut first = [0; BANDS + 1];
        let mut count = 0;
        let mut last_centre = 0.0;
        let hertz = 200.0 / (1 << lm) as f32;
        for band in 0..BANDS {
            first[band] = count;
            let bins = (BAND_EDGES[band + 1] - BAND_EDGES[band]) << lm;
            let mut parts = PARTS[band];
            while !bins.is_multiple_of(parts) {
                parts /= 2;
            }
            for part in 0..parts {
                let size = bins / parts;
                let start = (BAND_EDGES[band] << lm) + part * size;
                let (low, high) = (start as f32 * hertz, (start + size) as f32 * hertz);
                let middle = (low + high) / 2.0;
                let centre = bark(middle);
                let distance = centre - last_centre;
                last_centre = centre;
                let k = middle / 1000.0;
                let turn = std::f32::consts::TAU * middle / 48_000.0;
                let emphasis = 1.0 + DEEMPHASIS * DEEMPHASIS - 2.0 * DEEMPHASIS * turn.cos();
                // Terhardt's approximation of the threshold.
                let quiet = 3.64 * k.powf(-0.8) - 6.5 * (-0.6 * (k - 3.3).powi(2)).exp()
                    + 1e-3 * k.powf(3.6);
                let after = 0.008 + 0.022 * 100.0 / middle;
                let frame = 0.0025 * (1 << lm) as f32;
                slots[count] = Slot {
                    start,
                    size,
                    gain: from_db(LOUDEST) / (FULL_SCALE * FULL_SCALE) / emphasis,
                    quiet: from_db(quiet.min(90.0)),
                    share: (bark(high) - bark(low)) / parts as f32,
                    up: from_db(UP * distance),
                    down: from_db(DOWN * distance),
                    offset: from_db(-(0.25 * centre).max(3.0)),
                    keep: (-frame / after).exp(),
                };
                count += 1;
            }
        }
        first[BANDS] = count;
        Slots { slots, first }
    }
}

/// How much of a band's energy reaches the bands above and below it.
pub(super) struct Neighbours {
    up: [f32; BANDS],
    down: [f32; BANDS],
}

pub(super) static NEIGHBOURS: LazyLock<Neighbours> = LazyLock::new(|| {
    let centre = |band: usize| bark(100.0 * (BAND_EDGES[band] + BAND_EDGES[band + 1]) as f32);
    let distance = |band: usize| centre(band) - centre(band.saturating_sub(1));
    Neighbours {
        up: std::array::from_fn(|band| from_db(UP * distance(band))),
        down: std::array::from_fn(|band| from_db(DOWN * distance(band))),
    }
});

impl Neighbours {
    /// Adds to each band what reaches it from the others.
    pub(super) fn spread(&self, energies: &mut [f32; BANDS]) {
        let alone = *energies;
        let mut from_below = 0.0;
        for band in 0..BANDS {
            from_below *= self.up[band];
            energies[band] += from_below;
            from_below += alone[band];
        }
        let mut from_above = 0.0;
        for band in (0..BANDS).rev() {
            energies[band] += from_above;
            from_above = (from_above + alone[band]) * self.down[band];
        }
    }
}

/// How much noise in a band is heard.
#[derive(Clone, Copy, Default)]
pub(super) struct BandWeight {
    /// The cost of noise as strong as the band itself, in both channels, where they
    /// are heard one by one and in their sum.
    pub(super) noise: f32,
    /// The same in their difference, and the most that it can cost there: that of
    /// losing the difference.
    pub(super) apart: f32,
    pub(super) most_apart: f32,
}

/// What a frame hides, by view and slot.
pub(super) type Heard = [[f32; SLOTS]; VIEWS];

pub(super) struct Ear {
    /// What earlier frames still hide.
    past: Heard,
    /// The frame size `past` is for.
    lm: usize,
}

impl Ear {
    pub(super) fn new() -> Self {
        Ear {
            past: [[0.0; SLOTS]; VIEWS],
            lm: 0,
        }
    }

    /// Takes what a frame hides, as `listen` gave it, for the next ones.
    pub(super) fn remember(&mut self, heard: &Heard) {
        self.past = *heard;
    }

    /// `spectra` are as the MDCT gave them, in `blocks` interleaved blocks.
    pub(super) fn listen(
        &mut self,
        spectra: &[&[f32]],
        shape: Shape,
        blocks: usize,
    ) -> ([BandWeight; BANDS], Heard) {
        let layout = &LAYOUTS[shape.lm];
        let count = layout.first[BANDS];
        let slots = &layout.slots[..count];
        if self.lm != shape.lm {
            (self.past, self.lm) = ([[0.0; SLOTS]; VIEWS], shape.lm);
        }
        let views = if spectra.len() == 2 { VIEWS } else { 1 };
        let mut energies = [[0.0f32; SLOTS]; VIEWS];
        for (i, slot) in slots.iter().enumerate() {
            let bins = slot.start..slot.start + slot.size;
            let gain = slot.gain / blocks as f32;
            if let [left, right] = spectra {
                let (mut l, mut r, mut both) = (0.0f32, 0.0f32, 0.0f32);
                for (a, b) in left[bins.clone()].iter().zip(&right[bins]) {
                    l += a * a;
                    r += b * b;
                    both += a * b;
                }
                let mean = 0.25 * (l + r);
                energies[0][i] = gain * l;
                energies[1][i] = gain * r;
                energies[2][i] = gain * (mean + 0.5 * both).max(0.0);
                energies[3][i] = gain * (mean - 0.5 * both).max(0.0);
            } else {
                energies[0][i] = gain * spectra[0][bins].iter().map(|x| x * x).sum::<f32>();
            }
        }

        // The cost of a unit of noise in each slot.
        let mut costs = [[0.0f32; SLOTS]; VIEWS];
        let mut heard = self.past;
        for ((costs, energies), past) in
            costs.iter_mut().zip(&energies).zip(&mut heard).take(views)
        {
            let mut spread = *energies;
            let mut from_below = 0.0;
            for (i, slot) in slots.iter().enumerate() {
                from_below *= slot.up;
                spread[i] += from_below;
                from_below += energies[i];
            }
            let mut from_above = 0.0;
            for i in (0..count).rev() {
                spread[i] += from_above;
                from_above += energies[i];
                from_above *= slots[i].down;
            }
            for (i, slot) in slots.iter().enumerate() {
                past[i] = slot.keep * past[i] + (1.0 - slot.keep) * spread[i];
                let mask = spread[i].max(past[i]) * slot.offset + slot.quiet;
                costs[i] = slot.share / mask;
            }
        }

        let weights = std::array::from_fn(|band| {
            let range = layout.first[band]..layout.first[band + 1];
            // The band's energy in a view, and what as much noise, spread evenly over
            // it, costs in another.
            let energy = |view: usize| energies[view][range.clone()].iter().sum::<f32>();
            let cost = |view: usize| costs[view][range.clone()].iter().sum::<f32>();
            if views == 1 {
                return BandWeight {
                    noise: energy(0) * cost(0),
                    ..BandWeight::default()
                };
            }
            let (left, right) = (energy(0), energy(1));
            let mean = 0.25 * (left + right);
            BandWeight {
                noise: left * cost(0) + right * cost(1) + mean * cost(2),
                apart: mean * cost(3),
                most_apart: energy(3) * cost(3),
            }
        });
        (weights, heard)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::MAX_FRAME;

    const SHAPE: Shape = Shape { start: 0, end: BANDS, lm: 3, channels: 1 };

    /// Bands of the given amplitudes per bin.
    fn spectrum(level: impl Fn(usize) -> f32) -> [f32; MAX_FRAME] {
        let mut spectrum = [0.0; MAX_FRAME];
        for band in 0..BANDS {
            spectrum[BAND_EDGES[band] << 3..BAND_EDGES[band + 1] << 3].fill(level(band));
        }
        spectrum
    }

    #[test]
    fn loud_neighbours_and_the_threshold_hide_noise() {
        let weigh = |spectrum: &[f32]| {
            Ear::new().listen(&[spectrum], SHAPE, 1).0.map(|weight| weight.noise)
        };
        let even = weigh(&spectrum(|_| 100.0));
        // A band 40 dB below the one under it hardly matters, and one that is as much
        // below the one above it matters more than that.
        let above = weigh(&spectrum(|band| if band == 10 { 1.0 } else { 100.0 }));
        assert!(above[10] < 0.01 * even[10]);
        let lone_low = weigh(&spectrum(|band| if band == 9 { 10_000.0 } else { 100.0 }));
        assert!(lone_low[10] < 0.1 * even[10] && lone_low[8] < 0.5 * even[8]);
        assert!(lone_low[10] / even[10] < lone_low[8] / even[8] * 2.0);
        // Nobody hears what is this quiet.
        let quiet = weigh(&spectrum(|_| 0.001));
        assert!(quiet.iter().zip(&even).all(|(quiet, even)| *quiet < 0.01 * even));
    }

    #[test]
    fn a_small_difference_of_the_channels_cannot_cost_much() {
        let left = spectrum(|_| 100.0);
        let right = left.map(|value| 0.99 * value);
        let shape = Shape { channels: 2, ..SHAPE };
        let (weights, _) = Ear::new().listen(&[&left, &right], shape, 1);
        for weight in weights {
            assert!(weight.most_apart < 0.01 * weight.apart);
        }
    }
}
