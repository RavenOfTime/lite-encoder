//! The SILK layer (RFC 6716, section 4.2): linear prediction for speech, at 8, 12
//! or 16 kHz. Everything up to its output samples is in integers, and exact.
//!
//! A frame here is a SILK frame, of 10 or 20 ms: an Opus frame of 40 or 60 ms has
//! two or three of them.

mod comfort;
mod fixed;
mod frame;
mod loss;
mod lpc;
mod nlsf;
mod pulses;
mod resampler;
mod stereo;
mod synthesis;
mod tables;

use super::range::RangeDecoder;
use comfort::ComfortNoise;
use frame::{Coding, Indices, Parameters};
use loss::Concealment;
use lpc::MAX_ORDER;
use nlsf::{Codebook, Nlsf};
use pulses::MAX_PULSES;
use resampler::Resampler;
use stereo::Unmixer;
use tables::{LBRR_2_ICDF, LBRR_3_ICDF};

const SUBFRAME_MS: usize = 5;
/// Subframes in 20 ms.
const MAX_SUBFRAMES: usize = 4;
/// Samples at 16 kHz in a subframe, in a frame, and in what the long-term
/// prediction looks back at (20 ms).
const MAX_SUBFRAME: usize = 80;
const MAX_FRAME: usize = 320;
const MAX_LTP_MEMORY: usize = 320;
/// Frames in 60 ms.
const MAX_FRAMES: usize = 3;
/// Samples per channel at 48 kHz in the longest Opus frame with a SILK layer.
pub(crate) const MAX_OUTPUT: usize = 2880;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignalType {
    /// No speech.
    Inactive,
    Unvoiced,
    Voiced,
}

/// How an Opus frame uses SILK.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    /// Internal sample rate in kHz: 8, 12 or 16.
    pub(crate) rate: usize,
    /// Channels in the stream.
    pub(crate) channels: usize,
    /// 10, 20, 40 or 60 ms.
    pub(crate) milliseconds: usize,
}

/// The state of one channel: mid (or mono), or side.
#[derive(Clone)]
struct Channel {
    /// Sample rate in kHz, or 0 before the first frame.
    rate: usize,
    /// Subframes in a frame, 2 or 4.
    subframes: usize,
    resampler: Resampler,

    // What the next frame's symbols are relative to.
    last_gain: i32,
    last_nlsf: Nlsf,
    last_lag_index: i16,
    last_coded_voiced: bool,

    // The filters' memories.
    /// The last output samples, then room for half a frame.
    history: [i16; MAX_LTP_MEMORY + MAX_FRAME / 2],
    short_history: [i32; MAX_ORDER],
    /// The gain that `short_history` is relative to, in Q16.
    last_subframe_gain: i32,
    /// No frame since the state was cleared.
    after_reset: bool,

    // For losses.
    last_signal: SignalType,
    last_lag: usize,
    /// The last frame's excitation, in Q14.
    excitation: [i32; MAX_FRAME],
    /// Frames lost since the last good one.
    lost: u32,
    concealment: Concealment,
    comfort: ComfortNoise,
}

impl Channel {
    fn new() -> Self {
        Channel {
            rate: 0,
            subframes: MAX_SUBFRAMES,
            resampler: Resampler::new(0),
            last_gain: 10,
            last_nlsf: [0; MAX_ORDER],
            last_lag_index: 0,
            last_coded_voiced: false,
            history: [0; MAX_LTP_MEMORY + MAX_FRAME / 2],
            short_history: [0; MAX_ORDER],
            last_subframe_gain: 1 << 16,
            after_reset: true,
            last_signal: SignalType::Inactive,
            last_lag: 100,
            excitation: [0; MAX_FRAME],
            lost: 0,
            concealment: Concealment::new(0, 0),
            comfort: ComfortNoise::new(0, 0),
        }
    }

    fn subframe_length(&self) -> usize {
        self.rate * SUBFRAME_MS
    }

    fn frame_length(&self) -> usize {
        self.subframes * self.subframe_length()
    }

    fn ltp_memory(&self) -> usize {
        self.rate * 20
    }

    fn codebook(&self) -> &'static Codebook {
        if self.rate == 16 {
            &nlsf::WIDE
        } else {
            &nlsf::NARROW
        }
    }

    fn order(&self) -> usize {
        self.codebook().order
    }

    /// Prepares for frames of `subframes` at `rate`. A new rate starts afresh.
    fn configure(&mut self, rate: usize, subframes: usize) {
        self.subframes = subframes;
        if self.rate != rate {
            self.rate = rate;
            self.resampler = Resampler::new(rate);
            self.forget();
        }
    }

    /// Clears what frames build on each other with. The symbols' memory and the
    /// gain stay, as in the reference.
    fn forget(&mut self) {
        self.after_reset = true;
        self.last_lag = 100;
        self.last_gain = 10;
        self.last_signal = SignalType::Inactive;
        self.history = [0; MAX_LTP_MEMORY + MAX_FRAME / 2];
        self.short_history = [0; MAX_ORDER];
    }

    /// Reads and decodes one frame.
    fn decode(
        &mut self,
        range: &mut RangeDecoder,
        active: bool,
        coding: Coding,
        output: &mut [i16],
    ) {
        let indices = Indices::read(range, self, active, coding);
        let mut pulses = [0; MAX_PULSES];
        pulses::read(range, indices.signal, indices.high_offset, output.len(), &mut pulses);
        let mut parameters = Parameters::new(self, &indices, coding);
        self.synthesise(&indices, &mut parameters, &pulses, output);
        self.remember(indices.signal, &parameters);
        self.lost = 0;
        self.last_signal = indices.signal;
        self.after_reset = false;
        self.keep(output);
        self.join(output);
        self.learn_noise(&parameters);
        self.last_lag = parameters.lags[self.subframes - 1];
    }

    /// Makes up one frame that was lost.
    fn replace(&mut self, output: &mut [i16]) {
        self.conceal(output);
        self.keep(output);
        self.join(output);
        self.add_noise(output);
    }

    /// Puts a frame into the long-term prediction's memory.
    fn keep(&mut self, output: &[i16]) {
        let memory = self.ltp_memory();
        self.history.copy_within(output.len()..memory, 0);
        self.history[memory - output.len()..memory].copy_from_slice(output);
    }
}

/// The state of a SILK decoder for one stream.
pub(crate) struct SilkDecoder {
    /// Channels in the output.
    channels: usize,
    /// Channels in the last frame, 0 before the first.
    coded_channels: usize,
    states: [Channel; 2],
    unmixer: Unmixer,
    /// The last frame had no side channel.
    mid_only: bool,
}

/// Which frames of a packet have speech, and which have a copy for the packet
/// before.
#[derive(Clone, Copy, Default)]
struct Flags {
    active: [bool; MAX_FRAMES],
    copies: [bool; MAX_FRAMES],
}

impl SilkDecoder {
    pub(crate) fn new(channels: usize) -> Self {
        SilkDecoder {
            channels,
            coded_channels: 0,
            states: [Channel::new(), Channel::new()],
            unmixer: Unmixer::default(),
            mid_only: false,
        }
    }

    /// Clears the state after CELT frames. RFC 8251, section 3, adds the stereo
    /// state to what the reference cleared.
    pub(crate) fn reset(&mut self) {
        self.states = [Channel::new(), Channel::new()];
        self.unmixer = Unmixer::default();
        self.mid_only = false;
    }

    /// Decodes the SILK layer of one Opus frame into 16-bit samples at 48 kHz, or
    /// makes it up if there is no `range`.
    pub(crate) fn decode(
        &mut self,
        mut range: Option<&mut RangeDecoder>,
        layout: Layout,
        output: &mut [[i16; MAX_OUTPUT]; 2],
    ) {
        let Layout { rate, channels, milliseconds } = layout;
        let subframes = (milliseconds / SUBFRAME_MS).min(MAX_SUBFRAMES);
        let frames = milliseconds.div_ceil(20);
        let size = subframes * SUBFRAME_MS * rate;
        let output_size = subframes * SUBFRAME_MS * 48;

        // Going from mono to stereo and back.
        if channels > self.coded_channels {
            self.states[1] = Channel::new();
        }
        let mut was_stereo =
            channels == 1 && self.coded_channels == 2 && self.states[0].rate == rate;
        for state in &mut self.states[..channels] {
            state.configure(rate, subframes);
        }
        if channels == 2 && self.coded_channels == 1 && self.channels == 2 {
            self.unmixer.weights = [0; 2];
            self.unmixer.side = [0; 2];
            self.states[1].resampler = self.states[0].resampler.clone();
        }
        self.coded_channels = channels;

        let flags = match &mut range {
            Some(range) => self.read_flags(range, channels, frames),
            None => [Flags::default(); 2],
        };
        // Two samples from the frame before, then the frame.
        let mut samples = [[0i16; 2 + MAX_FRAME]; 2];
        for frame in 0..frames {
            let [mid, side] = &mut samples;
            let (mid, side) = (&mut mid[..2 + size], &mut side[..2 + size]);
            let mut weights = self.unmixer.weights;
            match &mut range {
                Some(range) => {
                    let mut mid_only = false;
                    if channels == 2 {
                        weights = stereo::read_weights(range);
                        mid_only = !flags[1].active[frame] && stereo::read_mid_only(range);
                    }
                    let first = if frame == 0 { Coding::Independent } else { Coding::Conditional };
                    self.states[0].decode(range, flags[0].active[frame], first, &mut mid[2..]);
                    if channels == 2 {
                        if mid_only {
                            side[2..].fill(0);
                        } else {
                            if self.mid_only {
                                self.states[1].forget();
                            }
                            let coding = match (frame, self.mid_only) {
                                (0, _) => Coding::Independent,
                                (_, true) => Coding::IndependentUnscaled,
                                _ => Coding::Conditional,
                            };
                            let active = flags[1].active[frame];
                            self.states[1].decode(range, active, coding, &mut side[2..]);
                        }
                    }
                    self.mid_only = mid_only;
                }
                None => {
                    self.states[0].replace(&mut mid[2..]);
                    if channels == 2 {
                        if self.mid_only {
                            side[2..].fill(0);
                        } else {
                            self.states[1].replace(&mut side[2..]);
                        }
                    }
                    for state in &mut self.states[..channels] {
                        state.last_gain = 10;
                    }
                }
            }

            let both = channels == 2 && self.channels == 2;
            if both {
                self.unmixer.unmix(mid, side, weights, rate);
            } else {
                self.unmixer.keep_mid(mid);
            }
            // The last sample waits for the next frame, which unmixing needs.
            let place = frame * output_size..(frame + 1) * output_size;
            let [left, right] = &mut *output;
            let (left, right) = (&mut left[place.clone()], &mut right[place]);
            let [first, second] = &mut self.states;
            first.resampler.process(&mid[1..=size], left);
            if both {
                second.resampler.process(&side[1..=size], right);
            } else if was_stereo && self.channels == 2 {
                // One last time through its own resampler, so that the right
                // channel has no gap.
                second.resampler.process(&mid[1..=size], right);
                was_stereo = false;
            } else {
                right.copy_from_slice(left);
            }
        }
    }

    /// Sections 4.2.3 to 4.2.5: the flags, and then the copies of earlier frames,
    /// which are read only to get past them.
    fn read_flags(
        &mut self,
        range: &mut RangeDecoder,
        channels: usize,
        frames: usize,
    ) -> [Flags; 2] {
        let mut flags = [Flags::default(); 2];
        let mut has_copies = [false; 2];
        for (flags, has_copies) in flags.iter_mut().zip(&mut has_copies).take(channels) {
            for active in &mut flags.active[..frames] {
                *active = range.bit(1);
            }
            *has_copies = range.bit(1);
        }
        for (flags, _) in flags.iter_mut().zip(has_copies).filter(|(_, has)| *has) {
            let mask = match frames {
                1 => 1,
                2 => range.symbol(&LBRR_2_ICDF, 8) + 1,
                _ => range.symbol(&LBRR_3_ICDF, 8) + 1,
            };
            flags.copies = std::array::from_fn(|frame| mask >> frame & 1 == 1);
        }
        for frame in 0..frames {
            for channel in 0..channels {
                if !flags[channel].copies[frame] {
                    continue;
                }
                if channels == 2 && channel == 0 {
                    stereo::read_weights(range);
                    if !flags[1].copies[frame] {
                        stereo::read_mid_only(range);
                    }
                }
                let coding = if frame > 0 && flags[channel].copies[frame - 1] {
                    Coding::Conditional
                } else {
                    Coding::Independent
                };
                let state = &mut self.states[channel];
                let indices = Indices::read(range, state, true, coding);
                let length = state.frame_length();
                let mut pulses = [0; MAX_PULSES];
                pulses::read(range, indices.signal, indices.high_offset, length, &mut pulses);
            }
        }
        flags
    }
}
