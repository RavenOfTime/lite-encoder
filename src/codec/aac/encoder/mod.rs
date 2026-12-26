//! An AAC-LC encoder of our own: ISO/IEC 14496-3, subpart 4, audio object
//! type 2 with 1024-sample frames. It is the counterpart of
//! [`AacDecoder`](super::AacDecoder) and shares its tables; the ideas behind
//! its choices come from the published literature and are named where they
//! are used.
//!
//! A frame goes through these steps:
//!
//! 1. [`attack`](crate::codec::sound_coding::attack) looks for sudden onsets, which decide between one long and
//!    eight short windows.
//! 2. [`filterbank`] gives the spectrum the decoder will be sent (MDCT) and
//!    the one the ear model works from (FFT).
//! 3. [`ear`](crate::codec::sound_coding::ear) works out how much noise every part
//!    of the spectrum hides.
//! 4. [`tns`] flattens frames whose sound swells and fades within a window,
//!    and [`stereo`] picks for every band of a pair how its channels are sent
//!    together.
//! 5. [`rate`] looks at the next few frames and sets the price of a bit: how
//!    much audible noise must go away for one more bit to be worth it.
//! 6. [`search`] picks the scale factors that make noise and bits at that
//!    price lowest, [`quantise`] counts the bits, [`sections`] groups the
//!    bands by codebook, and [`stream`] writes it all down.
//!
//! Everything a frame needs is known before its bits are, so the encoder
//! never repeats a frame unless it breaks the format's limits.

mod adts;
mod filterbank;
mod frame;
mod quantise;
mod rate;
mod search;
mod sections;
mod stereo;
mod stream;
mod tns;

pub use adts::AdtsHeaders;

use std::collections::VecDeque;

use filterbank::{Work, FRAME};
use frame::{Analyser, Element, Tools};
use rate::RateControl;
use search::{Choice, Habit, Scratch};
use stream::CodedChannel;

use super::decoder::config::{fixed_layout, ElementKind, Slot};
use super::decoder::filterbank::WindowSequence;
use super::decoder::ics::{INTENSITY_HCB, INTENSITY_HCB2, NOISE_HCB, ZERO_HCB};
use super::decoder::tables::SAMPLE_RATES;
use crate::codec::sound_coding::bits::BitWriter;
use crate::codec::sound_coding::price::{raise, BitCurve};
use crate::Error;

/// How many bits the encoder may use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AacRate {
    /// Bits per second, all channels together, counting the raw data blocks
    /// and not what a container adds to them.
    ///
    /// The rate is held over every few seconds, whatever the sound is: a
    /// frame may borrow from its neighbours as far as the format's bit
    /// reservoir allows, and what silence does not need is filled up with
    /// padding. A rate above what the format allows (6,144 bits per frame and
    /// channel, 288 kb/s per channel at 48 kHz) is lowered to that.
    Constant(u32),
    /// The same quality throughout, from 0.0 (smallest) to 1.0 (best),
    /// whatever it takes. 0.5 is meant to be transparent for most sound.
    /// Silence costs almost nothing.
    Quality(f32),
}

/// What an [`AacEncoder`] is asked to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AacSettings {
    /// One of the format's rates: 96000, 88200, 64000, 48000, 44100, 32000,
    /// 24000, 22050, 16000, 12000, 11025, 8000 or 7350 Hz.
    pub sample_rate: u32,
    /// 1 to 6, or 8. The speakers are those of the format's default channel
    /// configurations, in the order [`AacDecoder`](super::AacDecoder) gives
    /// them:
    ///
    /// | channels | order |
    /// |---|---|
    /// | 1 | centre |
    /// | 2 | left, right |
    /// | 3 | left, right, centre |
    /// | 4 | left, right, centre, back centre |
    /// | 5 | left, right, centre, back left, back right |
    /// | 6 | left, right, centre, low frequencies, back left, back right |
    /// | 8 | left, right, centre, low frequencies, back left, back right, side left, side right |
    ///
    /// The low-frequency channel keeps only its lowest 12 spectral lines, as
    /// the format wants it: up to 280 Hz at 48 kHz.
    pub channels: u16,
    pub rate: AacRate,
    /// The highest frequency to keep, in Hz. `None` picks one that suits the
    /// rate.
    pub bandwidth: Option<u32>,
}

/// The format's optional tools, for comparing with and without them. The
/// default is what measured best.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AacTools {
    /// Temporal noise shaping.
    pub noise_shaping: bool,
    /// Intensity stereo: one spectrum for both channels of a pair in high
    /// bands where that is hardly heard.
    pub intensity: bool,
    /// Noise substitution: only the energy of noise-like high bands that
    /// would otherwise stay empty. Off by default: it fills holes, but the
    /// added noise is never the original's.
    pub noise_substitution: bool,
}

impl Default for AacTools {
    fn default() -> AacTools {
        AacTools { noise_shaping: true, intensity: true, noise_substitution: false }
    }
}

/// What an [`AacEncoder`] has done so far. A pair of channels counts as one
/// element, and so does a single channel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AacStats {
    /// Elements with one long window between long windows.
    pub long: u64,
    /// Elements with a long window that leads to short ones.
    pub start: u64,
    /// Elements with eight short windows.
    pub short: u64,
    /// Elements with a long window that follows short ones.
    pub stop: u64,
    /// Elements with temporal noise shaping.
    pub noise_shaped: u64,
    /// Bands of all channels in which anything is sent.
    pub bands: u64,
    /// Those of them sent as middle and side; both channels count.
    pub mid_side: u64,
    /// Those sent as intensity stereo; only the right channel counts.
    pub intensity: u64,
    /// Those sent as noise.
    pub noise: u64,
}

impl AacStats {
    fn count(&mut self, element: &Element, max_band: usize, coded: &[CodedChannel]) {
        *match element.layout.sequence {
            WindowSequence::OnlyLong => &mut self.long,
            WindowSequence::LongStart => &mut self.start,
            WindowSequence::EightShort => &mut self.short,
            WindowSequence::LongStop => &mut self.stop,
        } += 1;
        self.noise_shaped += u64::from(element.tns.is_some());
        for channel in coded {
            for slot in element.layout.sent_slots(max_band) {
                let codebook = channel.codebooks[slot];
                self.bands += u64::from(codebook != ZERO_HCB);
                self.mid_side += u64::from(codebook != ZERO_HCB && element.mid_side[slot]);
                self.intensity += u64::from(codebook == INTENSITY_HCB || codebook == INTENSITY_HCB2);
                self.noise += u64::from(codebook == NOISE_HCB);
            }
        }
    }
}

/// What the settings come to in the format's terms.
#[derive(Debug, Clone)]
struct Format {
    sampling_index: usize,
    /// `channel_configuration`.
    configuration: u8,
    slots: Vec<Slot>,
    /// Channels that count for the format's limits: all but the
    /// low-frequency one.
    full_channels: usize,
    /// Bits per second, for a constant rate, within the format's limits.
    rate: Option<f64>,
}

impl Format {
    fn new(settings: &AacSettings) -> Result<Format, Error> {
        let AacSettings { sample_rate, channels, rate, bandwidth } = *settings;
        let sampling_index = SAMPLE_RATES
            .iter()
            .position(|&r| r == sample_rate)
            .ok_or_else(|| {
                let rates = SAMPLE_RATES.map(|r| r.to_string()).join(", ");
                Error::Spec(format!("AAC has no sample rate of {sample_rate} Hz, only {rates}"))
            })?;
        let configuration = match channels {
            1..=6 => channels as u8,
            8 => 7,
            _ => return Err(Error::Spec(format!("AAC has no default layout for {channels} channels (1 to 6 and 8 have one)"))),
        };
        if bandwidth == Some(0) {
            return Err(Error::Spec("an AAC bandwidth of 0 Hz leaves no sound".into()));
        }
        let slots = fixed_layout(u32::from(configuration));
        let full_channels = slots.iter().filter(|s| s.kind != ElementKind::Lfe).map(|s| s.kind.channels()).sum();
        let per_second = |bits: usize| (bits * full_channels) as f64 * f64::from(sample_rate) / FRAME as f64;
        let rate = match rate {
            AacRate::Constant(rate) => {
                let least = per_second(rate::LEAST_BITS).ceil();
                if f64::from(rate) < least {
                    return Err(Error::Spec(format!(
                        "{rate} b/s is too little for AAC with {channels} channels at {sample_rate} Hz, which takes at least {least} b/s"
                    )));
                }
                Some(f64::from(rate).min(per_second(rate::MOST_BITS)))
            }
            AacRate::Quality(quality) => {
                if !(0.0..=1.0).contains(&quality) {
                    return Err(Error::Spec(format!("an AAC quality of {quality} is outside 0 to 1")));
                }
                None
            }
        };
        Ok(Format { sampling_index, configuration, slots, full_channels, rate })
    }

    /// Most bits a raw data block may have.
    fn most_bits(&self) -> usize {
        rate::MOST_BITS * self.full_channels
    }
}

/// A frame on its way through the encoder.
struct Frame {
    elements: Vec<Element>,
    curve: BitCurve,
}

impl Frame {
    /// Roughly the bits the frame takes at a price in log2, before correction.
    fn bits(&mut self, price: f32) -> f64 {
        let elements = &self.elements;
        self.curve.bits(price, |price| {
            let channels = elements.iter().flat_map(|e| e.channels.iter().map(|c| (c, &e.layout.offsets)));
            channels.map(|(channel, offsets)| channel.entropy(offsets, price)).sum()
        })
    }
}

/// Encodes interleaved samples as AAC-LC.
///
/// Blocks come out a few frames later than their samples go in, since the
/// rate control looks ahead. The same samples give the same blocks however
/// they are cut into calls.
pub struct AacEncoder {
    format: Format,
    tools: Tools,
    analysers: Vec<Analyser>,
    work: Work,
    scratch: Scratch,
    choices: [Choice; 2],
    coded: [CodedChannel; 2],
    /// What the last frame sent, by element and channel, and what the one
    /// being coded does.
    habits: Vec<[Habit; 2]>,
    next_habits: Vec<[Habit; 2]>,
    /// Samples by channel, from the start of the next frame on.
    input: Vec<Vec<f32>>,
    /// Samples per channel given so far.
    given: u64,
    /// Frames analysed so far.
    analysed: u64,
    finished: bool,
    /// Frames analysed but not coded, oldest first.
    queue: VecDeque<Frame>,
    /// Frames done with, for their buffers.
    spare: Vec<Frame>,
    rate: RateControl,
    stats: AacStats,
}

impl AacEncoder {
    /// Fails when the format has no such sample rate or channel count, or
    /// when the rate is too low for them.
    pub fn new(settings: AacSettings) -> Result<Self, Error> {
        Self::with_tools(settings, AacTools::default())
    }

    /// Like [`new`](Self::new), with a choice of the format's tools.
    pub fn with_tools(settings: AacSettings, tools: AacTools) -> Result<Self, Error> {
        let format = Format::new(&settings)?;
        let rate = RateControl::new(&settings, &format);
        let bandwidth = settings.bandwidth.unwrap_or_else(|| rate::bandwidth(&settings, &format));
        Ok(AacEncoder {
            tools: Tools::new(settings.sample_rate, format.sampling_index, bandwidth, tools),
            analysers: format.slots.iter().map(Analyser::new).collect(),
            work: Work::new(),
            scratch: Scratch::new(),
            choices: [Choice::new(), Choice::new()],
            coded: [CodedChannel::new(), CodedChannel::new()],
            habits: vec![[Habit::new(), Habit::new()]; format.slots.len()],
            next_habits: vec![[Habit::new(), Habit::new()]; format.slots.len()],
            // Before the first sample lies a frame of silence.
            input: vec![vec![0.0; FRAME]; usize::from(settings.channels)],
            given: 0,
            analysed: 0,
            finished: false,
            queue: VecDeque::new(),
            spare: Vec::new(),
            rate,
            stats: AacStats::default(),
            format,
        })
    }

    /// The `AudioSpecificConfig` for MP4 and Matroska.
    pub fn audio_specific_config(&self) -> Vec<u8> {
        // Object type 2 (LC), then a GASpecificConfig of zeros: 1024 lines,
        // no core coder, no extension.
        let bits = (2u16 << 11) | ((self.format.sampling_index as u16) << 7) | (u16::from(self.format.configuration) << 3);
        bits.to_be_bytes().to_vec()
    }

    /// Samples per channel to drop at the start of the decoded sound.
    pub fn delay(&self) -> u32 {
        FRAME as u32
    }

    /// What was used in the blocks given out so far.
    pub fn stats(&self) -> AacStats {
        self.stats
    }

    /// Take interleaved samples, any number of whole frames, with ±1.0 as
    /// full scale; louder ones are allowed. Gives the `raw_data_block`s that
    /// are complete, often none.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<Vec<u8>>, Error> {
        if self.finished {
            return Err(Error::Encode("the AAC encoder is finished and takes no more samples".into()));
        }
        let channels = self.input.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(Error::Encode(format!("{} samples are no whole number of frames of {channels} channels", samples.len())));
        }
        if let Some(at) = samples.iter().position(|x| !x.is_finite()) {
            return Err(Error::Encode(format!("sample {at} of the block is {}, not a number that can be encoded", samples[at])));
        }
        for (c, channel) in self.input.iter_mut().enumerate() {
            // Louder samples than this would leave the scale factors' range.
            let limited = |x: f32| x.clamp(-256.0, 256.0);
            if let (2, pairs) = (channels, samples.as_chunks::<2>().0) {
                channel.extend(pairs.iter().map(|pair| limited(pair[c & 1])));
            } else {
                channel.extend(samples.chunks_exact(channels).map(|frame| limited(frame[c])));
            }
        }
        self.given += (samples.len() / channels) as u64;
        let mut blocks = Vec::new();
        self.analyse_all(&mut blocks);
        Ok(blocks)
    }

    /// The rest of the blocks. All blocks together decode to at least
    /// [`delay`](Self::delay) samples more than were given.
    pub fn finish(&mut self) -> Result<Vec<Vec<u8>>, Error> {
        let mut blocks = Vec::new();
        if self.finished {
            return Ok(blocks);
        }
        self.finished = true;
        // One frame for the delay, whose window starts with silence.
        let frames = 1 + self.given.div_ceil(FRAME as u64);
        let missing = (frames - self.analysed) as usize;
        for channel in &mut self.input {
            channel.resize((missing + 2) * FRAME, 0.0);
        }
        self.analyse_all(&mut blocks);
        while let Some(block) = self.code_next() {
            blocks.push(block);
        }
        Ok(blocks)
    }

    /// Analyse every frame whose samples are there, and code those the rate
    /// control has seen enough frames after.
    fn analyse_all(&mut self, blocks: &mut Vec<Vec<u8>>) {
        let mut start = 0;
        // A frame's window covers two frames of samples, and the choice of
        // window needs to see the one after.
        while self.input[0].len() >= start + 3 * FRAME {
            let mut frame = self.spare.pop().unwrap_or_else(|| Frame {
                elements: self.format.slots.iter().map(|s| Element::new(s.kind)).collect(),
                curve: BitCurve::default(),
            });
            frame.curve.clear();
            let price = self.rate.price().exp2();
            for (analyser, element) in self.analysers.iter_mut().zip(&mut frame.elements) {
                analyser.analyse(&self.tools, &self.input, start, price, element, &mut self.work);
            }
            self.queue.push_back(frame);
            self.analysed += 1;
            start += FRAME;
            if self.queue.len() > rate::AHEAD {
                blocks.extend(self.code_next());
            }
        }
        for channel in &mut self.input {
            channel.drain(..start);
        }
    }

    /// Code the oldest frame of the queue at the price that suits it and the
    /// ones after it, or at a higher one if it needs more bits than there
    /// are.
    fn code_next(&mut self) -> Option<Vec<u8>> {
        self.rate.plan(&mut self.queue);
        let mut frame = self.queue.pop_front()?;
        let planned = self.rate.price();
        let most = self.rate.room();
        let mut price = planned;
        let (writer, stats) = loop {
            let (writer, stats) = self.write(&mut frame, price);
            if writer.bit_length() + stream::END_BITS <= most {
                break (writer, stats);
            }
            price = raise(planned, price);
        };
        self.stats = stats;
        std::mem::swap(&mut self.habits, &mut self.next_habits);
        self.rate.learn(writer.bit_length() + stream::END_BITS, price, &mut frame);
        let block = stream::finish_block(writer, self.rate.least_bits());
        self.rate.spend(8 * block.len());
        self.spare.push(frame);
        Some(block)
    }

    /// Quantise a frame at a price and write its elements. Also gives the
    /// statistics with this frame counted in.
    fn write(&mut self, frame: &mut Frame, price: f32) -> (BitWriter, AacStats) {
        let mut writer = BitWriter::new();
        let mut stats = self.stats;
        // Elements of one kind are told apart by their tags.
        let mut tags = [0u32; 3];
        let habits = self.habits.iter().zip(&mut self.next_habits);
        for (element, (habits, next_habits)) in frame.elements.iter_mut().zip(habits) {
            let count = element.channels.len();
            let (choices, coded) = (&mut self.choices[..count], &mut self.coded[..count]);
            for ((channel, choice), habit) in element.channels.iter_mut().zip(choices.iter_mut()).zip(habits) {
                channel.choose(&element.layout.offsets, price.exp2(), habit, &mut self.scratch, choice);
            }
            let max_band = stream::quantise_element(element, choices, coded);
            let tag = &mut tags[element.kind as usize];
            stream::write_element(&mut writer, element, *tag, max_band, coded);
            *tag += 1;
            stats.count(element, max_band, coded);
            for (habit, coded) in next_habits.iter_mut().zip(coded.iter()) {
                let sent = (0..element.layout.bands).map(|b| b < max_band && coded.codebooks[b] != ZERO_HCB);
                habit.note(!element.layout.is_short(), sent);
            }
        }
        (writer, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Noise through a low-pass: the smaller `pole`, the duller.
    fn hiss(count: usize, seed: u32, pole: f32) -> Vec<f32> {
        let mut state = seed;
        let (mut a, mut b) = (0.0f32, 0.0f32);
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                a += pole * (state as i32 as f32 / 2f32.powi(31) - a);
                b += pole * (a - b);
                b
            })
            .collect()
    }

    /// Of the bands above 4 kHz, the share that is sent in one frame and not
    /// in the one before or the other way round.
    fn switched(pole: f32, rate: u32) -> f32 {
        const FRAMES: usize = 60;
        let (one, two) = (hiss(FRAMES * FRAME, 1, pole), hiss(FRAMES * FRAME, 2, pole));
        let samples: Vec<f32> = one.iter().zip(&two).flat_map(|(a, b)| [0.5 * a + 0.25 * b, 0.5 * a - 0.25 * b]).collect();
        let mut encoder = AacEncoder::new(AacSettings { sample_rate: 48000, channels: 2, rate: AacRate::Constant(rate), bandwidth: None }).unwrap();
        let (mut last, mut switched, mut all) = (Vec::new(), 0, 0);
        for part in samples.chunks(2 * FRAME) {
            // At most one frame is coded for each that goes in, so its
            // choices are still there. The start of the sound is not steady.
            if encoder.encode(part).unwrap().is_empty() || encoder.analysed < 20 {
                continue;
            }
            let layout = &encoder.spare[0].elements[0].layout;
            assert!(!layout.is_short());
            let high = layout.offsets.partition_point(|&line| line < 170)..layout.bands;
            let sent: Vec<bool> = encoder.coded.iter().flat_map(|c| high.clone().map(|b| c.codebooks[b] != ZERO_HCB)).collect();
            switched += sent.iter().zip(&last).filter(|(now, before)| now != before).count();
            all += sent.len();
            last = sent;
        }
        assert!(all > 500);
        switched as f32 / all as f32
    }

    #[test]
    fn high_bands_do_not_come_and_go_in_steady_sound() {
        for pole in [0.1, 0.3, 1.0] {
            for rate in [32_000, 48_000, 64_000] {
                let share = switched(pole, rate);
                assert!(share < 0.05, "{pole} {rate}: {:.1} %", 100.0 * share);
            }
        }
    }
}
