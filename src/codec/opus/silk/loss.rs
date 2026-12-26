//! Making up frames that were lost, and joining the next good one to them (RFC
//! 6716, section 4.4).
//!
//! None of this is normative. The method is that of the RFC's `silk/PLC.c`: the
//! excitation goes on, the voiced part at the last pitch and the rest drawn at
//! random from the last frame, both quieter each time.

use super::fixed::{
    divide, energy, invert, mul16, mul32, next_random, round_shift, saturate16, square_root,
};
use super::frame::{Parameters, LTP_TAPS};
use super::lpc::{self, Filter, MAX_ORDER};
use super::{Channel, SignalType, MAX_FRAME, MAX_LTP_MEMORY, MAX_SUBFRAME};

/// The last samples of the excitation, from which random ones are drawn.
const RANDOM_SPAN: usize = 128;
/// Limits for the gain of the pitch in the first lost frame, in Q14: 0.7 to 0.95.
const PITCH_GAINS: (i32, i32) = (11469, 15565);

/// What is kept of the last frame.
#[derive(Clone)]
pub(super) struct Concealment {
    /// The rate it was made for, in kHz.
    rate: usize,
    /// Pitch lag in Q8.
    lag: i32,
    /// Gain of the pitch in Q14, and of the random part.
    pitch_gain: i32,
    random_gain: i32,
    filter: Filter,
    /// Gains of the last two subframes in Q16.
    gains: [i32; 2],
    ltp_scale: i16,
    subframe: usize,
    subframes: usize,
    seed: i32,
    /// The energy of the last made-up frame, while a good one has not yet joined.
    energy: Option<(i32, u32)>,
}

impl Concealment {
    pub(super) fn new(rate: usize, frame: usize) -> Self {
        Concealment {
            rate,
            lag: (frame as i32) << 7,
            pitch_gain: 0,
            random_gain: 0,
            filter: [0; MAX_ORDER],
            gains: [1 << 16; 2],
            ltp_scale: 0,
            subframe: 20,
            subframes: 2,
            seed: 0,
            energy: None,
        }
    }
}

impl Channel {
    fn check_concealment(&mut self) {
        if self.concealment.rate != self.rate {
            self.concealment = Concealment::new(self.rate, self.frame_length());
        }
    }

    /// Notes what a good frame would leave for a lost one.
    pub(super) fn remember(&mut self, signal: SignalType, parameters: &Parameters) {
        self.check_concealment();
        let (size, last) = (self.subframe_length(), self.subframes - 1);
        let state = &mut self.concealment;
        state.pitch_gain = 0;
        if signal == SignalType::Voiced {
            // The strongest filter within the last pitch period.
            let mut best = 0;
            for k in (0..=last).rev() {
                if (last - k) * size >= parameters.lags[last] {
                    break;
                }
                let gain: i32 = parameters.long_term[k].iter().map(|&tap| i32::from(tap)).sum();
                if gain > best {
                    best = gain;
                    state.lag = (parameters.lags[k] as i32) << 8;
                }
            }
            let (least, most) = PITCH_GAINS;
            state.pitch_gain = match best {
                ..=0 => 0,
                // Scaled to the limit, with the reference's rounding.
                _ if best < least => (best * ((least << 10) / best)) >> 10,
                _ if best > most => (best * ((most << 14) / best)) >> 14,
                _ => best,
            };
        } else {
            state.lag = (18 * self.rate as i32) << 8;
        }
        state.filter = parameters.short_term[1];
        state.ltp_scale = parameters.ltp_scale;
        state.gains = [parameters.gains[last - 1], parameters.gains[last]];
        state.subframe = size;
        state.subframes = self.subframes;
    }

    /// Makes up a frame.
    pub(super) fn conceal(&mut self, output: &mut [i16]) {
        self.check_concealment();
        let order = self.order();
        let memory = self.ltp_memory();
        let voiced = self.last_signal == SignalType::Voiced;
        let first_loss = self.lost == 0;
        let state = &mut self.concealment;
        if self.after_reset {
            state.filter = [0; MAX_ORDER];
        }

        // Draw from whichever of the last two subframes is quieter: a sudden sound
        // should not go on.
        let gains = state.gains.map(|gain| gain >> 6);
        let loudness = |k: usize| {
            let start = (k + state.subframes - 2) * state.subframe;
            let mut scaled = [0i16; MAX_SUBFRAME];
            for (value, &sample) in scaled[..state.subframe]
                .iter_mut()
                .zip(&self.excitation[start..])
            {
                *value = saturate16(mul32(sample, gains[k]) >> 8);
            }
            energy(&scaled[..state.subframe])
        };
        let ((first, first_shift), (second, second_shift)) = (loudness(0), loudness(1));
        let quieter_end = if first >> second_shift < second >> first_shift {
            (state.subframes - 1) * state.subframe
        } else {
            state.subframes * state.subframe
        };
        let random_from = quieter_end.saturating_sub(RANDOM_SPAN);

        // How fast both parts die away, in Q15.
        let later = usize::from(!first_loss);
        let pitch_decay = [32440, 31130][later];
        let mut random_decay = if voiced { [31130, 26214][later] } else { [32440, 29491][later] };
        lpc::widen(&mut state.filter[..order], 64881);
        let filter = &state.filter[..order];
        if first_loss {
            state.random_gain = 1 << 14;
            if voiced {
                let rest = (state.random_gain - state.pitch_gain).max(3277);
                state.random_gain = (rest * i32::from(state.ltp_scale)) >> 14;
            } else {
                // A filter with much gain makes noise sound like a tone.
                let inverse = lpc::inverse_gain(filter).clamp(1 << 22, 1 << 27) << 3;
                random_decay = mul16(inverse, random_decay as i16) >> 14;
            }
        }

        // The excitation of the last samples, in Q14.
        let mut lag = round_shift(state.lag, 8) as usize;
        let mut history = [0i32; MAX_LTP_MEMORY + MAX_FRAME];
        let from = memory - lag - order - LTP_TAPS / 2;
        let mut residual = [0i16; MAX_LTP_MEMORY];
        lpc::residual(filter, &self.history[from..memory], &mut residual[from..memory]);
        let inverse_gain = invert(state.gains[1], 46).min(i32::MAX >> 1);
        for (value, &sample) in history.iter_mut().zip(&residual[..memory]) {
            *value = mul16(inverse_gain, sample);
        }
        let mut now = memory;
        for _ in 0..self.subframes {
            for _ in 0..self.rate * super::SUBFRAME_MS {
                let pitch = mul16(history[now - lag], state.pitch_gain as i16);
                state.seed = next_random(state.seed);
                let index = (state.seed >> 25) as usize & (RANDOM_SPAN - 1);
                let random = mul16(
                    self.excitation[random_from + index],
                    state.random_gain as i16,
                );
                history[now] = pitch.wrapping_add(random).wrapping_add(2) << 2;
                now += 1;
            }
            state.pitch_gain = (pitch_decay * state.pitch_gain) >> 15;
            state.random_gain = (state.random_gain * random_decay) >> 15;
            // The pitch falls a little, down to 18 ms.
            let longest = (18 * self.rate as i32) << 8;
            state.lag = (state.lag + mul16(state.lag, 655)).min(longest);
            lag = round_shift(state.lag, 8) as usize;
        }

        let mut short = [0i32; MAX_ORDER + MAX_FRAME];
        short[..MAX_ORDER].copy_from_slice(&self.short_history);
        for (i, value) in output.iter_mut().enumerate() {
            let mut predicted = (order / 2) as i32;
            for (j, &tap) in filter.iter().enumerate() {
                predicted = predicted.wrapping_add(mul16(short[MAX_ORDER + i - 1 - j], tap));
            }
            let sample = history[memory + i].wrapping_add(predicted << 4);
            short[MAX_ORDER + i] = sample;
            *value = saturate16(round_shift(mul32(sample, gains[1]), 8));
        }
        self.short_history
            .copy_from_slice(&short[output.len()..output.len() + MAX_ORDER]);
        self.last_lag = lag;
        self.lost += 1;
    }

    /// Fades a good frame in, if it is louder than the made-up one before it.
    pub(super) fn join(&mut self, output: &mut [i16]) {
        if self.lost > 0 {
            self.concealment.energy = Some(energy(output));
            return;
        }
        let Some((made, made_shift)) = self.concealment.energy.take() else {
            return;
        };
        let (new, new_shift) = energy(output);
        let shift = made_shift.max(new_shift);
        let (made, new) = (made >> (shift - made_shift), new >> (shift - new_shift));
        if new <= made {
            return;
        }
        // The square root of the ratio in Q16, rising to 1 four times as fast as
        // the frame is long.
        let ratio = divide(made, new, 24);
        let mut gain = square_root(ratio) << 4;
        let step = (((1 << 16) - gain) / output.len() as i32) << 2;
        for value in output {
            if gain > 1 << 16 {
                break;
            }
            *value = mul16(gain, *value) as i16;
            gain += step;
        }
    }
}
