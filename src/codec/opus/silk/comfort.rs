//! Comfort noise for lost frames: once the last sound has died away, noise like
//! the background before it goes on. After the RFC's `silk/CNG.c`; not
//! normative.

use super::fixed::{mul16, mul32, next_random, round_shift, saturate16};
use super::frame::Parameters;
use super::lpc::{self, MAX_ORDER};
use super::nlsf::Nlsf;
use super::{Channel, SignalType, MAX_FRAME};

#[derive(Clone)]
pub(super) struct ComfortNoise {
    /// The rate it was made for, in kHz.
    rate: usize,
    /// The spectrum and the gain (in Q16) of frames without speech, averaged over
    /// time.
    nlsf: Nlsf,
    gain: i32,
    /// Excitation of such frames, newest first.
    excitation: [i32; MAX_FRAME],
    /// The filter's memory, in Q10.
    history: [i32; MAX_ORDER],
    seed: i32,
}

impl ComfortNoise {
    pub(super) fn new(rate: usize, order: usize) -> Self {
        // A flat spectrum: frequencies at equal distances.
        let step = i32::from(i16::MAX) / (order as i32 + 1);
        ComfortNoise {
            rate,
            nlsf: std::array::from_fn(|i| if i < order { (step * (i as i32 + 1)) as i16 } else { 0 }),
            gain: 0,
            excitation: [0; MAX_FRAME],
            history: [0; MAX_ORDER],
            seed: 3_176_576,
        }
    }
}

impl Channel {
    fn check_comfort_noise(&mut self) {
        if self.comfort.rate != self.rate {
            self.comfort = ComfortNoise::new(self.rate, self.order());
        }
    }

    /// After a good frame: learns from it if it has no speech.
    pub(super) fn learn_noise(&mut self, parameters: &Parameters) {
        self.check_comfort_noise();
        self.comfort.history = [0; MAX_ORDER];
        if self.last_signal != SignalType::Inactive {
            return;
        }
        let size = self.subframe_length();
        let used = self.frame_length();
        let noise = &mut self.comfort;
        for (average, &new) in noise.nlsf.iter_mut().zip(&self.last_nlsf) {
            let change = i32::from(new) - i32::from(*average);
            *average += mul16(change, 16348) as i16;
        }
        let gains = &parameters.gains[..self.subframes];
        let mut loudest = 0;
        for (k, &gain) in gains.iter().enumerate() {
            if gain > gains[loudest] {
                loudest = k;
            }
        }
        noise.excitation.copy_within(..used - size, size);
        noise.excitation[..size].copy_from_slice(&self.excitation[loudest * size..][..size]);
        for &gain in gains {
            noise.gain += mul16(gain - noise.gain, 4634);
        }
    }

    /// Adds noise to a made-up frame.
    pub(super) fn add_noise(&mut self, output: &mut [i16]) {
        self.check_comfort_noise();
        let order = self.order();
        let noise = &mut self.comfort;
        let filter = lpc::from_nlsf(&noise.nlsf[..order]);
        // The largest power of two, less one, that is not longer than the frame.
        let mut mask = 255;
        while mask > output.len() {
            mask >>= 1;
        }
        let mut history = [0i32; MAX_ORDER + MAX_FRAME];
        history[..MAX_ORDER].copy_from_slice(&noise.history);
        for (i, value) in output.iter_mut().enumerate() {
            noise.seed = next_random(noise.seed);
            let index = (noise.seed >> 24) as usize & mask;
            let source = saturate16(mul32(noise.excitation[index], noise.gain >> 4));
            let mut predicted = (order / 2) as i32;
            for (j, &tap) in filter[..order].iter().enumerate() {
                predicted = predicted.wrapping_add(mul16(history[MAX_ORDER + i - 1 - j], tap));
            }
            history[MAX_ORDER + i] = i32::from(source).wrapping_add(predicted << 4);
            // The reference plays the filter's prediction without the new
            // excitation. It is heard whenever nothing is sent, so do the same.
            *value = value.saturating_add(saturate16(round_shift(predicted, 6)));
        }
        noise
            .history
            .copy_from_slice(&history[output.len()..output.len() + MAX_ORDER]);
    }
}
