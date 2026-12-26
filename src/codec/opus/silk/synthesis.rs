//! From pulses to sound (RFC 6716, section 4.2.7.9): the excitation goes through
//! the long-term and then the short-term prediction filter.
//!
//! These are the integer steps of the RFC's `silk/decode_core.c`: the output is
//! the same to the last bit.

use super::fixed::{divide, invert, mul16, mul32, next_random, round_shift, saturate16};
use super::frame::{Indices, Parameters, LTP_TAPS};
use super::lpc::{self, MAX_ORDER};
use super::pulses::MAX_PULSES;
use super::{Channel, SignalType, MAX_FRAME, MAX_LTP_MEMORY, MAX_SUBFRAME, MAX_SUBFRAMES};

/// Pulses are this much closer to zero than whole numbers, in Q14.
const LEVEL_ADJUST: i32 = 80 << 4;
/// Quantisation offsets in Q14, by voiced or not and by offset type (table 53).
const OFFSETS: [[i32; 2]; 2] = [[100 << 4, 240 << 4], [32 << 4, 100 << 4]];

impl Channel {
    /// Makes one frame's samples.
    pub(super) fn synthesise(
        &mut self,
        indices: &Indices,
        parameters: &mut Parameters,
        pulses: &[i32; MAX_PULSES],
        output: &mut [i16],
    ) {
        let voiced = indices.signal == SignalType::Voiced;
        let size = self.subframe_length();
        let order = self.order();
        let memory = self.ltp_memory();

        // Section 4.2.7.8.6: the excitation in Q14. Its signs are random.
        let offset = OFFSETS[usize::from(voiced)][usize::from(indices.high_offset)];
        let mut seed = i32::from(indices.seed);
        for (value, &pulse) in self.excitation.iter_mut().zip(&pulses[..output.len()]) {
            seed = next_random(seed);
            let level = (pulse << 14) - LEVEL_ADJUST * pulse.signum() + offset;
            *value = if seed < 0 { -level } else { level };
            seed = seed.wrapping_add(pulse);
        }

        // The long-term filter's memory: what the short-term filter would leave of
        // the last samples, in Q15 and relative to the gain.
        let mut long_history = [0i32; MAX_LTP_MEMORY + MAX_FRAME];
        let mut short_history = [0i32; MAX_ORDER + MAX_SUBFRAME];
        short_history[..MAX_ORDER].copy_from_slice(&self.short_history);

        for k in 0..self.subframes {
            let filter = &parameters.short_term[k / 2][..order];
            let gain = parameters.gains[k];
            let mut inverse_gain = invert(gain, 47);
            let mut change = 1 << 16;
            if gain != self.last_subframe_gain {
                // The memories are relative to the gain, so they change with it.
                change = divide(self.last_subframe_gain, gain, 16);
                for value in &mut short_history[..MAX_ORDER] {
                    *value = mul32(change, *value);
                }
            }
            self.last_subframe_gain = gain;

            // After a loss inside a voiced sound, let its pitch fade out.
            let fade_pitch = self.lost > 0
                && self.last_signal == SignalType::Voiced
                && !voiced
                && k < MAX_SUBFRAMES / 2;
            if fade_pitch {
                parameters.long_term[k] = [0, 0, 4096, 0, 0];
                parameters.lags[k] = self.last_lag;
            }

            let start = k * size;
            let excitation = &self.excitation[start..start + size];
            let mut source = [0i32; MAX_SUBFRAME];
            let source = &mut source[..size];
            if voiced || fade_pitch {
                let lag = parameters.lags[k];
                let now = memory + start;
                if k == 0 || (k == 2 && parameters.interpolated) {
                    // The filter is new: work the memory out again from the
                    // samples.
                    if k == 2 {
                        self.history[memory..now].copy_from_slice(&output[..start]);
                    }
                    let first = memory - lag - order - LTP_TAPS / 2;
                    let mut residual = [0i16; MAX_LTP_MEMORY];
                    let residual = &mut residual[first..memory];
                    let samples = &self.history[first + start..now];
                    lpc::residual(filter, samples, residual);
                    if k == 0 {
                        inverse_gain = mul16(inverse_gain, parameters.ltp_scale) << 2;
                    }
                    let kept = lag + LTP_TAPS / 2;
                    let residual = &residual[residual.len() - kept..];
                    for (value, &sample) in long_history[now - kept..now].iter_mut().zip(residual) {
                        *value = mul16(inverse_gain, sample);
                    }
                } else if change != 1 << 16 {
                    for value in &mut long_history[now - lag - LTP_TAPS / 2..now] {
                        *value = mul32(change, *value);
                    }
                }

                let taps = parameters.long_term[k];
                for i in 0..size {
                    let from = now + i - lag - LTP_TAPS / 2;
                    let around = &long_history[from..from + LTP_TAPS];
                    let mut predicted = 2i32;
                    for (&sample, &tap) in around.iter().rev().zip(&taps) {
                        predicted = predicted.wrapping_add(mul16(sample, tap));
                    }
                    source[i] = excitation[i].wrapping_add(predicted << 1);
                    long_history[now + i] = source[i] << 1;
                }
            } else {
                source.copy_from_slice(excitation);
            }

            let gain = gain >> 6;
            let output = &mut output[start..start + size];
            let short = &mut short_history[..MAX_ORDER + size];
            // Two copies with a filter of known size: the loop is the busiest one
            // of the decoder.
            if order == MAX_ORDER {
                short_term::<MAX_ORDER>(filter, source, gain, short, output);
            } else {
                short_term::<10>(filter, source, gain, short, output);
            }
            short_history.copy_within(size..size + MAX_ORDER, 0);
        }
        self.short_history.copy_from_slice(&short_history[..MAX_ORDER]);
    }
}

/// Section 4.2.7.9.2. `history` is in Q14: the last 16 samples, then room for the
/// new ones. The gain is in Q10.
fn short_term<const ORDER: usize>(
    filter: &[i16],
    source: &[i32],
    gain: i32,
    history: &mut [i32],
    output: &mut [i16],
) {
    let filter: &[i16; ORDER] = filter.try_into().expect("a filter of this order");
    for (i, (&source, output)) in source.iter().zip(output).enumerate() {
        let last: &[i32; ORDER] = history[i + MAX_ORDER - ORDER..i + MAX_ORDER]
            .try_into()
            .expect("a slice of this length");
        let mut predicted = (ORDER / 2) as i32;
        for j in 0..ORDER {
            predicted = predicted.wrapping_add(mul16(last[ORDER - 1 - j], filter[j]));
        }
        let sample = source.wrapping_add(predicted << 4);
        history[i + MAX_ORDER] = sample;
        *output = saturate16(round_shift(mul32(sample, gain), 8));
    }
}
