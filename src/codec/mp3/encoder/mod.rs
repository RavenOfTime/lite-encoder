//! An MP3 encoder of our own: ISO/IEC 11172-3 Layer III, its low sampling
//! rates of ISO/IEC 13818-3, and MPEG-2.5. It is the counterpart of
//! [`Mp3Decoder`](super::Mp3Decoder) and shares its tables; the ideas behind
//! its choices come from the published literature and are named where they are
//! used.
//!
//! A frame has two granules of 576 samples, or one at the low sampling rates,
//! and goes through these steps:
//!
//! 1. [`listen`] looks for sudden onsets, which decide between long and short
//!    windows, works out with a model of the ear how much noise every band
//!    hides, and picks for every frame of a pair whether its channels are sent
//!    as they are or as sum and difference.
//! 2. [`filterbank`] gives the spectrum the decoder will be sent.
//! 3. [`rate`] looks at the next few frames and sets the price of a bit: how
//!    much audible noise must go away for one more bit to be worth it.
//! 4. [`search`] picks the gains that make noise and bits at that price lowest,
//!    with what [`huffman`] finds to be the best tables.
//! 5. [`stream`] writes it all down, and spreads the frames' data over the
//!    frames before them, the format's bit reservoir.

mod filterbank;
mod huffman;
mod lanes;
mod listen;
mod part;
mod rate;
mod search;
mod stream;

use std::collections::VecDeque;

use listen::{Heard, Listener, Tools, AFTER, BEFORE};
use part::Part;
use rate::{linear, RateControl, Retry};
use search::{Coded, Habit, Search, Task};
use stream::{Assembly, GranuleCode};

use super::bands::LINES;
use super::header::{FrameHeader, Layer};
use super::side_info::BlockType;
use crate::codec::sound_coding::price::BitCurve;
use crate::Error;

/// How many bits the encoder may use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mp3Rate {
    /// Bits per second, all channels together: one of the format's rates.
    /// 32 to 48 kHz have 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224,
    /// 256 and 320 kb/s; the lower sampling rates have 8, 16, 24, 32, 40, 48,
    /// 56, 64, 80, 96, 112, 128, 144 and 160 kb/s. Every frame has the same
    /// length, give or take a byte, but frames lend each other what they don't
    /// need.
    Constant(u32),
    /// Bits per second on average over the whole sound, from the lowest to the
    /// highest of the rates above. Every frame gets the length it needs.
    Average(u32),
    /// The same quality throughout, from 0.0 (best) to 9.0 (smallest), whatever
    /// it takes: the scale of ffmpeg's `-q:a` for MP3. For stereo music at
    /// 44.1 kHz it comes to some 230 kb/s at 0, 170 at 2, 140 at 4, 100 at 6
    /// and 75 at 9.
    Quality(f32),
}

/// What an [`Mp3Encoder`] is asked to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mp3Settings {
    /// One of the format's rates: 48000, 44100, 32000, 24000, 22050, 16000,
    /// 12000, 11025 or 8000 Hz.
    pub sample_rate: u32,
    /// 1, or 2 for left and right.
    pub channels: u16,
    pub rate: Mp3Rate,
}

/// The sample rates of MP3.
pub const SAMPLE_RATES: [u32; 9] = [48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000];

/// Samples the decoder's filter banks and ours are late by together, 1057, and
/// enough silence before the sound to make it the delay that most MP3 files
/// have: players without any other information leave that out.
const DELAY: usize = 1105;
const SILENCE: usize = DELAY - 1057;
/// Most channels there are.
const MAX_CHANNELS: usize = 2;
/// Most bits of one channel of a granule: `part2_3_length` has 12.
const MOST_PART_BITS: usize = 4095;

/// One granule on its way through the encoder.
struct GranuleParts {
    heard: Heard,
    parts: Vec<Part>,
}

/// A frame on its way through the encoder.
struct Frame {
    granules: Vec<GranuleParts>,
    /// Sent as sum and difference.
    joined: bool,
    curve: BitCurve,
}

impl Frame {
    /// Roughly the bits the frame takes at a price in log2, before correction.
    fn bits(&mut self, price: f32) -> f64 {
        let granules = &self.granules;
        self.curve.bits(price, |price| {
            let parts = granules.iter().flat_map(|granule| granule.parts.iter().map(|part| (part, granule.heard.layout)));
            parts.map(|(part, layout)| part.entropy(layout, price)).sum()
        })
    }
}

/// Encodes interleaved samples as MP3 frames.
///
/// Frames come out some time after their samples go in, since the rate control
/// looks ahead and a frame holds data of the ones after it. The same samples
/// give the same frames however they are cut into calls.
pub struct Mp3Encoder {
    header: FrameHeader,
    tools: Tools,
    listener: Listener,
    /// By granule and channel of a frame.
    searches: Vec<Vec<Search>>,
    coded: Vec<Vec<Coded>>,
    /// What the last granule sent, by channel.
    habits: Vec<Habit>,
    /// Samples by channel, from [`BEFORE`] the next granule on.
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
    assembly: Assembly,
}

impl Mp3Encoder {
    /// Fails when the format has no such sample rate, channel count or bit
    /// rate.
    pub fn new(settings: Mp3Settings) -> Result<Self, Error> {
        let Mp3Settings { sample_rate, channels, rate } = settings;
        if !(1..=2).contains(&channels) {
            return Err(Error::Spec(format!("MP3 has 1 or 2 channels, not {channels}")));
        }
        let header = header(sample_rate, channels as u8).ok_or_else(|| {
            let rates = SAMPLE_RATES.map(|r| r.to_string()).join(", ");
            Error::Spec(format!("MP3 has no sample rate of {sample_rate} Hz, only {rates}"))
        })?;
        let constant = rate::check(rate, &header)?;
        let channels = usize::from(channels);
        let granules = header.samples as usize / LINES;
        Ok(Mp3Encoder {
            tools: Tools::new(&header, rate::bandwidth(&settings)),
            listener: Listener::new(channels),
            searches: (0..granules).map(|_| (0..channels).map(|_| Search::new()).collect()).collect(),
            coded: (0..granules).map(|_| (0..channels).map(|_| Coded::new()).collect()).collect(),
            habits: vec![Habit::new(); channels],
            input: vec![vec![0.0; BEFORE + SILENCE]; channels],
            given: 0,
            analysed: 0,
            finished: false,
            queue: VecDeque::new(),
            spare: Vec::new(),
            rate: RateControl::new(&settings, &header, constant),
            assembly: Assembly::default(),
            header,
        })
    }

    /// Samples per channel to drop at the start of the decoded sound, those
    /// included by which every decoder is late.
    pub fn delay(&self) -> u32 {
        DELAY as u32
    }

    /// Samples per channel in a frame: 1152, or 576 below 32 kHz.
    pub fn frame_samples(&self) -> u32 {
        self.header.samples
    }

    /// Take interleaved samples, any number for all channels, with ±1.0 as full
    /// scale; louder ones are allowed. Gives the frames that are complete,
    /// often none.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<Vec<u8>>, Error> {
        if self.finished {
            return Err(Error::Encode("the MP3 encoder is finished and takes no more samples".into()));
        }
        let channels = self.input.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(Error::Encode(format!("{} samples can't be shared out to {channels} channels", samples.len())));
        }
        if let Some(at) = samples.iter().position(|x| !x.is_finite()) {
            return Err(Error::Encode(format!("sample {at} of the block is {}, not a number that can be encoded", samples[at])));
        }
        for (c, channel) in self.input.iter_mut().enumerate() {
            // Louder samples than this would leave the range of the gains.
            channel.extend(samples.chunks_exact(channels).map(|frame| frame[c].clamp(-256.0, 256.0)));
        }
        self.given += (samples.len() / channels) as u64;
        let mut frames = Vec::new();
        self.analyse_all(&mut frames);
        Ok(frames)
    }

    /// The rest of the frames. All frames together decode to at least
    /// [`delay`](Self::delay) samples more than were given.
    pub fn finish(&mut self) -> Result<Vec<Vec<u8>>, Error> {
        let mut frames = Vec::new();
        if self.finished {
            return Ok(frames);
        }
        self.finished = true;
        let samples = self.header.samples as usize;
        let all = (self.given + DELAY as u64).div_ceil(samples as u64);
        let missing = (all - self.analysed) as usize;
        let length = BEFORE + (missing - 1) * samples + self.reach();
        for channel in &mut self.input {
            channel.resize(length, 0.0);
        }
        self.analyse_all(&mut frames);
        while self.code_next(&mut frames) {}
        frames.extend(self.assembly.finish());
        Ok(frames)
    }

    /// Samples a frame takes to analyse, from its first one on.
    fn reach(&self) -> usize {
        self.header.samples as usize - LINES + AFTER
    }

    /// Analyse every frame whose samples are there, and code those the rate
    /// control has seen enough frames after.
    fn analyse_all(&mut self, frames: &mut Vec<Vec<u8>>) {
        let samples = self.header.samples as usize;
        let mut start = BEFORE;
        while self.input[0].len() >= start + self.reach() {
            let channels = self.input.len();
            let mut frame = self.spare.pop().unwrap_or_else(|| Frame {
                granules: (0..samples / LINES)
                    .map(|_| GranuleParts { heard: Heard::new(&self.tools), parts: (0..channels).map(|_| Part::new()).collect() })
                    .collect(),
                joined: false,
                curve: BitCurve::default(),
            });
            frame.curve.clear();
            let price = linear(self.rate.price());
            // How much dearer it is to send a pair as sum and difference.
            let mut dearer = 0.0;
            for (g, granule) in frame.granules.iter_mut().enumerate() {
                self.listener.analyse(&self.tools, &self.input, start + g * LINES, &mut granule.heard, &mut granule.parts);
                if channels == 2 {
                    let [apart, joint] = listen::stereo_costs(&granule.heard, &granule.parts, price);
                    dearer += joint - apart;
                }
            }
            frame.joined = dearer < 0.0;
            for granule in &mut frame.granules {
                listen::settle(&granule.heard, &mut granule.parts, frame.joined);
                for part in &mut granule.parts {
                    part.prepare(granule.heard.layout);
                }
            }
            self.queue.push_back(frame);
            self.analysed += 1;
            start += samples;
            if self.queue.len() > rate::AHEAD {
                self.code_next(frames);
            }
        }
        for channel in &mut self.input {
            channel.drain(..start - BEFORE);
        }
    }

    /// Code the oldest frame of the queue at the price that suits it and the
    /// ones after it, or at a higher one if it needs more bits than there are.
    /// Says whether there was one.
    fn code_next(&mut self, out: &mut Vec<Vec<u8>>) -> bool {
        self.rate.plan(&mut self.queue);
        let Some(mut frame) = self.queue.pop_front() else {
            return false;
        };
        let planned = self.rate.price();
        let most = 8 * self.rate.reservoir.room();
        for search in self.searches.iter_mut().flatten() {
            search.clear();
        }
        let mut retry = Retry::new(planned);
        loop {
            let bits = self.code(&mut frame, retry.price);
            if bits <= most {
                self.rate.learn(bits, retry.price, &mut frame);
                break;
            }
            retry.again(bits, most, |price| frame.bits(price));
        }
        for (granule, coded) in frame.granules.iter().zip(&self.coded) {
            for (habit, coded) in self.habits.iter_mut().zip(coded) {
                habit.note(granule.heard.block, granule.heard.layout, coded);
            }
        }
        out.extend(self.write(&frame));
        self.spare.push(frame);
        true
    }

    /// Choose how to send a frame at a price in log2. Gives the bits of its main
    /// data.
    fn code(&mut self, frame: &mut Frame, price: f32) -> usize {
        let crowded = self.rate.is_crowded(frame, price);
        let mut bits = 0;
        let mut habits = self.habits.clone();
        for (g, granule) in frame.granules.iter().enumerate() {
            let Heard { block, layout, .. } = granule.heard;
            let (before, now) = self.coded.split_at_mut(g);
            let shares = g == 1 && block != BlockType::Short && frame.granules[0].heard.block != BlockType::Short;
            for (c, part) in granule.parts.iter().enumerate() {
                let coded = &mut now[0][c];
                let mut retry = Retry::new(if crowded { self.rate.price_of(part, layout, price) } else { price });
                loop {
                    let task = Task {
                        part,
                        block,
                        layouts: self.tools.layouts(),
                        layout,
                        lsf: self.header.is_lsf(),
                        price: linear(retry.price),
                        habit: &habits[c],
                        before: shares.then(|| &before[0][c].choice.factors),
                    };
                    self.searches[g][c].choose(&task, coded);
                    let used = coded.bits() as usize;
                    if crowded && retry.is_first() {
                        self.rate.learn_part(used, part.entropy(layout, linear(retry.price)));
                    }
                    if used <= MOST_PART_BITS {
                        break;
                    }
                    retry.again(used, MOST_PART_BITS, |price| part.entropy(layout, linear(price)).into());
                }
                bits += coded.bits() as usize;
                habits[c].note(block, layout, coded);
            }
        }
        bits
    }

    /// Write the frame that was coded last.
    fn write(&mut self, frame: &Frame) -> Vec<Vec<u8>> {
        let codes: Vec<GranuleCode> = frame
            .granules
            .iter()
            .zip(&self.coded)
            .map(|(granule, coded)| GranuleCode {
                block: granule.heard.block,
                channels: std::array::from_fn(|c| {
                    let c = c.min(coded.len() - 1);
                    (&coded[c], &granule.parts[c].values)
                }),
            })
            .collect();
        let main = stream::main_data(&self.header, self.tools.layouts(), &codes);
        let main_data_begin = self.rate.reservoir.fill();
        let (slot, stuffing) = self.rate.reservoir.spend(main.len());
        let front = stream::front(&self.header, &slot, main_data_begin, frame.joined, &codes);
        self.rate.spend(8 * (front.len() + slot.main_bytes));
        self.assembly.add(front, slot.main_bytes, &main, stuffing)
    }
}

/// A header for this sample rate and channel count, if the format has them.
fn header(sample_rate: u32, channels: u8) -> Option<FrameHeader> {
    let mode = if channels == 2 { 1 } else { 3 };
    [3u8, 2, 0]
        .into_iter()
        .flat_map(|version| (0..3u8).map(move |rate| [0xff, 0xe0 | version << 3 | 1 << 1 | 1, 1 << 4 | rate << 2, mode << 6]))
        .filter_map(|bytes| FrameHeader::parse(&bytes))
        .find(|header| header.sample_rate == sample_rate && header.layer == Layer::III)
}
