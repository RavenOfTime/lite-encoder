//! What a SILK frame says about itself before its excitation (RFC 6716, sections
//! 4.2.7.3 to 4.2.7.7), and the filter settings that follow from it.

use super::fixed::{exp2, mul16};
use super::lpc::{self, Filter};
use super::nlsf::{self, Nlsf};
use super::tables::{
    CONTOURS, CONTOURS_10MS, CONTOURS_10MS_NARROW, CONTOURS_NARROW, CONTOUR_10MS_ICDF,
    CONTOUR_10MS_NARROW_ICDF, CONTOUR_ICDF, CONTOUR_NARROW_ICDF, GAIN_DELTA_ICDF, GAIN_HIGH_ICDF,
    LAG_DELTA_ICDF, LAG_HIGH_ICDF, LTP_0_ICDF, LTP_1_ICDF, LTP_2_ICDF, LTP_FILTERS, LTP_SCALES,
    LTP_SCALE_ICDF, NLSF_INTERPOLATION_ICDF, PERIODICITY_ICDF, TYPE_ACTIVE_ICDF,
    TYPE_INACTIVE_ICDF,
};
use super::{Channel, SignalType, MAX_SUBFRAMES};
use crate::codec::opus::range::RangeDecoder;

/// Taps of the long-term prediction filter.
pub(super) const LTP_TAPS: usize = 5;

/// Whether a frame builds on the one before it in the same packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Coding {
    Independent,
    /// The first side frame after some that were left out: independent, but
    /// without a scale for the long-term prediction.
    IndependentUnscaled,
    Conditional,
}

/// The symbols of a frame, up to its excitation.
#[derive(Debug, Clone, Copy)]
pub(super) struct Indices {
    pub(super) signal: SignalType,
    /// The larger of the two quantisation offsets.
    pub(super) high_offset: bool,
    gains: [i8; MAX_SUBFRAMES],
    nlsf: nlsf::Indices,
    /// Quarters of the way from the last frame's frequencies to this one's, that
    /// the first half of the frame uses. 4 is all of it.
    interpolation: u8,
    lag: i16,
    contour: u8,
    /// Rows of `LTP_FILTERS`.
    filters: [u8; MAX_SUBFRAMES],
    ltp_scale: u8,
    pub(super) seed: u8,
}

/// Uniform symbols, in steps of 1/256 (tables 12, 30 and 43).
pub(super) static UNIFORM_4: [u8; 4] = [192, 128, 64, 0];
static UNIFORM_6: [u8; 6] = [213, 171, 128, 85, 43, 0];
static UNIFORM_8: [u8; 8] = [224, 192, 160, 128, 96, 64, 32, 0];

impl Indices {
    /// Reads the symbols of one frame of `channel`. Copies for lost packets are
    /// always `active`.
    pub(super) fn read(
        range: &mut RangeDecoder,
        channel: &mut Channel,
        active: bool,
        coding: Coding,
    ) -> Self {
        let subframes = channel.subframes;
        let kind = if active {
            2 + range.symbol(&TYPE_ACTIVE_ICDF, 8)
        } else {
            range.symbol(&TYPE_INACTIVE_ICDF, 8)
        };
        let signal = [SignalType::Inactive, SignalType::Unvoiced, SignalType::Voiced][kind >> 1];
        let voiced = signal == SignalType::Voiced;

        // Section 4.2.7.4. The first gain is a number of its own, or like the
        // others a difference.
        let mut gains = [0; MAX_SUBFRAMES];
        for (i, gain) in gains[..subframes].iter_mut().enumerate() {
            *gain = if i == 0 && coding != Coding::Conditional {
                let high = range.symbol(&GAIN_HIGH_ICDF[signal as usize], 8);
                (high << 3 | range.symbol(&UNIFORM_8, 8)) as i8
            } else {
                range.symbol(&GAIN_DELTA_ICDF, 8) as i8
            };
        }

        let nlsf = channel.codebook().read(range, voiced);
        let interpolation = if subframes == MAX_SUBFRAMES {
            range.symbol(&NLSF_INTERPOLATION_ICDF, 8) as u8
        } else {
            4
        };

        let mut lag = 0;
        let mut contour = 0;
        let mut filters = [0; MAX_SUBFRAMES];
        let mut ltp_scale = 0;
        if voiced {
            // Section 4.2.7.6.1: the lag, or how it changed.
            let change = if coding == Coding::Conditional && channel.last_coded_voiced {
                range.symbol(&LAG_DELTA_ICDF, 8) as i16
            } else {
                0
            };
            lag = if change > 0 {
                channel.last_lag_index + change - 9
            } else {
                let high = range.symbol(&LAG_HIGH_ICDF, 8);
                let low = match channel.rate {
                    16 => range.symbol(&UNIFORM_8, 8),
                    12 => range.symbol(&UNIFORM_6, 8),
                    _ => range.symbol(&UNIFORM_4, 8),
                };
                (high * channel.rate / 2 + low) as i16
            };
            channel.last_lag_index = lag;
            let table: &[u8] = match (channel.rate, subframes) {
                (8, MAX_SUBFRAMES) => &CONTOUR_NARROW_ICDF,
                (8, _) => &CONTOUR_10MS_NARROW_ICDF,
                (_, MAX_SUBFRAMES) => &CONTOUR_ICDF,
                _ => &CONTOUR_10MS_ICDF,
            };
            contour = range.symbol(table, 8) as u8;

            // Section 4.2.7.6.2.
            let (table, first): (&[u8], _) = match range.symbol(&PERIODICITY_ICDF, 8) {
                0 => (&LTP_0_ICDF, 0),
                1 => (&LTP_1_ICDF, 8),
                _ => (&LTP_2_ICDF, 24),
            };
            for filter in &mut filters[..subframes] {
                *filter = first + range.symbol(table, 8) as u8;
            }
            if coding == Coding::Independent {
                ltp_scale = range.symbol(&LTP_SCALE_ICDF, 8) as u8;
            }
        }
        channel.last_coded_voiced = voiced;
        let seed = range.symbol(&UNIFORM_4, 8) as u8;
        Indices {
            signal,
            high_offset: kind & 1 == 1,
            gains,
            nlsf,
            interpolation,
            lag,
            contour,
            filters,
            ltp_scale,
            seed,
        }
    }
}

/// The filters of one frame.
#[derive(Debug, Clone, Copy)]
pub(super) struct Parameters {
    /// By subframe, in Q16.
    pub(super) gains: [i32; MAX_SUBFRAMES],
    /// The short-term filters of the two halves of the frame.
    pub(super) short_term: [Filter; 2],
    /// Whether these are different.
    pub(super) interpolated: bool,
    /// Pitch lags by subframe, in samples.
    pub(super) lags: [usize; MAX_SUBFRAMES],
    /// Long-term filters by subframe, in Q14.
    pub(super) long_term: [[i16; LTP_TAPS]; MAX_SUBFRAMES],
    /// Scale of the long-term filter's memory from before the frame, in Q14.
    pub(super) ltp_scale: i16,
}

impl Parameters {
    pub(super) fn new(channel: &mut Channel, indices: &Indices, coding: Coding) -> Self {
        let gains = read_gains(channel, &indices.gains, coding);

        let codebook = channel.codebook();
        let order = codebook.order;
        let nlsf = codebook.dequantise(&indices.nlsf);
        let last = lpc::from_nlsf(&nlsf[..order]);
        // Section 4.2.7.5.5. After a reset there is nothing to come from.
        let interpolated = indices.interpolation < 4 && !channel.after_reset;
        let first = if interpolated {
            let between: Nlsf = std::array::from_fn(|i| {
                let old = i32::from(channel.last_nlsf[i]);
                let step = i32::from(indices.interpolation) * (i32::from(nlsf[i]) - old);
                (old + (step >> 2)) as i16
            });
            lpc::from_nlsf(&between[..order])
        } else {
            last
        };
        channel.last_nlsf = nlsf;
        let mut short_term = [first, last];
        if channel.lost > 0 {
            // The filter's memory is made up, so don't let it ring for long.
            for filter in &mut short_term {
                lpc::widen(&mut filter[..order], 63570);
            }
        }

        let mut parameters = Parameters {
            gains,
            short_term,
            interpolated,
            lags: [0; MAX_SUBFRAMES],
            long_term: [[0; LTP_TAPS]; MAX_SUBFRAMES],
            ltp_scale: 0,
        };
        if indices.signal == SignalType::Voiced {
            parameters.lags = lags(channel, indices);
            for (filter, &index) in parameters.long_term.iter_mut().zip(&indices.filters) {
                *filter = LTP_FILTERS[usize::from(index)].map(|tap| i16::from(tap) << 7);
            }
            parameters.ltp_scale = LTP_SCALES[usize::from(indices.ltp_scale)];
        }
        parameters
    }
}

/// Section 4.2.7.4: gains in Q16 from their indices. They are 1.369 dB apart.
fn read_gains(channel: &mut Channel, indices: &[i8], coding: Coding) -> [i32; MAX_SUBFRAMES] {
    let mut gains = [0; MAX_SUBFRAMES];
    let mut last = channel.last_gain;
    for (i, gain) in gains[..channel.subframes].iter_mut().enumerate() {
        let index = i32::from(indices[i]);
        last = if i == 0 && coding != Coding::Conditional {
            // It cannot fall by more than 16 steps at once.
            index.max(last - 16)
        } else {
            // Above a threshold, steps count double.
            let change = index - 4;
            let threshold = 8 + last;
            last + if change > threshold { 2 * change - threshold } else { change }
        }
        .clamp(0, 63);
        // 1907825 is 29.11 in Q16; 2090 is the lowest gain's logarithm in Q7.
        *gain = exp2((mul16_wide(1_907_825, last) + 2090).min(3967));
    }
    channel.last_gain = last;
    gains
}

/// `a * b / 2^16` for a small `b`.
fn mul16_wide(a: i32, b: i32) -> i32 {
    mul16(a, b as i16)
}

/// Section 4.2.7.6.1: the lag of each subframe.
fn lags(channel: &Channel, indices: &Indices) -> [usize; MAX_SUBFRAMES] {
    let contour = usize::from(indices.contour);
    let offsets: &[i8] = match (channel.rate, channel.subframes) {
        (8, MAX_SUBFRAMES) => &CONTOURS_NARROW[contour],
        (8, _) => &CONTOURS_10MS_NARROW[contour],
        (_, MAX_SUBFRAMES) => &CONTOURS[contour],
        _ => &CONTOURS_10MS[contour],
    };
    // 2 ms to 18 ms.
    let (shortest, longest) = (2 * channel.rate as i32, 18 * channel.rate as i32);
    let mut lags = [0; MAX_SUBFRAMES];
    for (lag, &offset) in lags.iter_mut().zip(offsets) {
        let value = shortest + i32::from(indices.lag) + i32::from(offset);
        *lag = value.clamp(shortest, longest) as usize;
    }
    lags
}
