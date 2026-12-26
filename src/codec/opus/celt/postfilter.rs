//! The pitch post-filter (RFC 6716, section 4.3.7.1): a comb filter that brings
//! back the harmonics the encoder's pre-filter took down.

use super::mdct::{OVERLAP, WINDOW};

/// Shortest pitch period, in samples.
pub(crate) const MIN_PERIOD: usize = 15;

/// The three taps on each side of the period (the outer ones come in pairs), by
/// tap set.
const TAPS: [[f32; 3]; 3] = [
    [0.306_640_62, 0.217_041_02, 0.129_638_67],
    [0.463_867_2, 0.268_066_4, 0.0],
    [0.799_804_7, 0.100_097_656, 0.0],
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Comb {
    pub(crate) period: usize,
    pub(crate) gain: f32,
    pub(crate) tap_set: usize,
}

impl Comb {
    pub(crate) const OFF: Comb = Comb {
        period: MIN_PERIOD,
        gain: 0.0,
        tap_set: 0,
    };

    pub(crate) fn taps(&self) -> [f32; 3] {
        TAPS[self.tap_set].map(|tap| tap * self.gain)
    }

    /// The filter's part of one sample. `history` is the five samples around one
    /// period ago.
    #[inline(always)]
    pub(crate) fn sum(taps: [f32; 3], history: &[f32]) -> f32 {
        taps[0] * history[2]
            + taps[1] * (history[1] + history[3])
            + taps[2] * (history[0] + history[4])
    }
}

/// Filters `samples[start..]` in place: `from` fades into `to` over the first 120
/// samples. The filter's own output is what it takes its history from.
pub(crate) fn filter(samples: &mut [f32], start: usize, from: Comb, to: Comb) {
    if from.gain == 0.0 && to.gain == 0.0 {
        return;
    }
    let end = samples.len();
    let fade_end = if from == to { start } else { (start + OVERLAP).min(end) };
    let window = &*WINDOW;
    let (old, new) = (from.taps(), to.taps());
    for i in start..fade_end {
        let fade = window[i - start] * window[i - start];
        let around = |period: usize| &samples[i - period - 2..i - period + 3];
        let before = Comb::sum(old, around(from.period));
        let after = Comb::sum(new, around(to.period));
        samples[i] += (1.0 - fade) * before + fade * after;
    }
    if to.gain == 0.0 {
        return;
    }
    // A run of up to `period - 2` samples does not depend on itself.
    let mut position = fade_end;
    while position < end {
        let run = (to.period - 2).min(end - position);
        let (before, now) = samples.split_at_mut(position);
        let history = &before[position - to.period - 2..];
        for (value, around) in now[..run].iter_mut().zip(history.windows(5)) {
            *value += Comb::sum(new, around);
        }
        position += run;
    }
}
