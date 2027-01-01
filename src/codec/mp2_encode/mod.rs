//! An encoder for MPEG audio Layer II (MP2), the sound of DVDs, video CDs and
//! digital television: ISO/IEC 11172-3, and the low sampling rates of ISO/IEC
//! 13818-3. It shares its tables with [the decoder](crate::codec::mp3).
//!
//! A frame has 1152 samples and goes through these steps:
//!
//! 1. [`listen`] works out with a model of the ear how much noise every subband
//!    hides. The model and its numbers are those of `sound_coding::ear`, mostly
//!    from ITU-R BS.1387.
//! 2. [`bank`] gives the 36 samples of each of the 32 subbands.
//! 3. [`ways`] finds what each subband can be coded with, and the noise that
//!    leaves, by trying it.
//! 4. The bits of the frame go where they take away the most audible noise, one
//!    step after the other. Every frame has the same number of them.
//!
//! In a pair of channels, the upper subbands can have their samples in common. That
//! is done where it leaves less noise altogether, which is so at low bit rates.

mod bank;
mod listen;
mod ways;

use bank::{analyse, Bands, HISTORY};
use listen::{Audibility, Listener, AFTER, BEFORE};
use ways::{factors, level, Find, FindJoint, Pair, Way, PART};

use crate::avx2;
use crate::codec::mp3::layer12::allocation_table;
use crate::codec::mp3::FrameHeader;
use crate::codec::sound_coding::bits::BitWriter;
use crate::Error;

const SUBBANDS: usize = 32;
/// Samples of each subband in a frame.
const SLOTS: usize = 36;
/// Samples of a frame.
const FRAME: usize = SUBBANDS * SLOTS;
/// How many parts of a frame can have scale factors of their own.
const PARTS: usize = 3;

/// Lists of ways to code the subbands: for both channels, and for both together.
const LISTS: usize = 3 * SUBBANDS;

/// The first subband that both channels can have in common.
const LOWEST_BOUND: usize = 4;

/// The sample rates of the format.
pub const SAMPLE_RATES: [u32; 6] = [48000, 44100, 32000, 24000, 22050, 16000];

/// What an [`Mp2Encoder`] is asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mp2Settings {
    /// One of [`SAMPLE_RATES`].
    pub sample_rate: u32,
    /// 1, or 2 for left and right.
    pub channels: u16,
    /// Bits per second, all channels together: one of [`bit_rates`].
    pub bit_rate: u32,
}

/// The bit rates there are at a sample rate, from the lowest up.
pub fn bit_rates(sample_rate: u32) -> [u32; 14] {
    std::array::from_fn(|i| {
        let found = header_bytes(sample_rate, 1, i as u8 + 1).and_then(|bytes| FrameHeader::parse(&bytes));
        found.and_then(|header| header.bitrate).unwrap_or(0)
    })
}

/// A header without its padding and mode extension.
fn header_bytes(sample_rate: u32, channels: u16, rate: u8) -> Option<[u8; 4]> {
    let place = SAMPLE_RATES.iter().position(|&known| known == sample_rate)?;
    // 44.1 kHz comes first in the header. MPEG-1 has version 3 and MPEG-2 2.
    let (version, place) = (3 - place as u8 / 3, [1, 0, 2][place % 3]);
    let mode = if channels == 2 { 0 } else { 3 };
    // Layer II without a checksum, and an original.
    Some([0xff, 0xe0 | version << 3 | 2 << 1 | 1, rate << 4 | place << 2, mode << 6 | 4])
}

/// Encodes interleaved samples as frames of layer II.
///
/// The same samples give the same frames however they are cut into calls.
pub struct Mp2Encoder {
    settings: Mp2Settings,
    header: FrameHeader,
    bytes: [u8; 4],
    /// Bytes of a frame without padding.
    plain_length: usize,
    listener: Listener,
    partitions: [f32; SUBBANDS],
    /// The levels that each subband can have, by the number for that. Subbands
    /// behind the last one are never sent.
    rows: Vec<&'static [u32]>,
    /// Samples by channel, from [`BEFORE`] the next frame on.
    input: Vec<Vec<f32>>,
    /// Samples per channel given so far.
    given: u64,
    frames: u64,
    is_finished: bool,
    /// Whether the last frame had samples for both channels.
    was_joint: bool,
    work: Work,
}

/// What a frame needs room for.
struct Work {
    /// By channel.
    bands: Vec<Bands>,
    audibility: Vec<Audibility>,
    /// What each subband can be coded with, one channel after the other, and then
    /// what both can be coded with together.
    ways: Vec<Vec<Way>>,
    /// The scale factors of the second channel for the last ones.
    seconds: Vec<Vec<[u8; PARTS]>>,
    all: Vec<Way>,
    steps: Vec<Step>,
}

/// From one way to code a subband to the next one.
#[derive(Debug, Clone, Copy)]
struct Step {
    /// How much less noise there is for each bit.
    gain: f32,
    bits: u32,
    list: u16,
    way: u16,
}

/// How a frame is coded.
#[derive(Debug, Clone)]
struct Shares {
    /// Subbands from here on have their samples in common.
    bound: usize,
    /// Which way of each list of [`Work::ways`].
    chosen: [u16; LISTS],
    cost: f32,
}

impl Mp2Encoder {
    /// Fails when the format has no such sample rate, channel count or bit rate.
    pub fn new(settings: Mp2Settings) -> Result<Self, Error> {
        let Mp2Settings { sample_rate, channels, bit_rate } = settings;
        if !(1..=2).contains(&channels) {
            return Err(Error::Spec(format!("MP2 has 1 or 2 channels, not {channels}")));
        }
        if !SAMPLE_RATES.contains(&sample_rate) {
            let rates = SAMPLE_RATES.map(|rate| rate.to_string()).join(", ");
            return Err(Error::Spec(format!("MP2 has no sample rate of {sample_rate} Hz, only {rates}")));
        }
        let rates = bit_rates(sample_rate);
        let known = rates.iter().position(|&known| known == bit_rate);
        let found = known.and_then(|place| header_bytes(sample_rate, channels, place as u8 + 1));
        let Some((bytes, header)) = found.and_then(|bytes| Some((bytes, FrameHeader::parse(&bytes)?))) else {
            let rates = rates.map(|rate| (rate / 1000).to_string()).join(", ");
            return Err(Error::Spec(format!(
                "MP2 has no bit rate of {bit_rate} b/s at {sample_rate} Hz, only {rates} kb/s"
            )));
        };
        let (table, limit) = allocation_table(&header);
        let rows = (0..limit).filter_map(|subband| table.iter().find(|row| subband < row.0)).map(|row| row.1);
        let channels = usize::from(channels);
        let listener = Listener::new(sample_rate, channels);
        let lists = (channels + 1) * limit;
        Ok(Self {
            settings,
            header,
            bytes,
            plain_length: header.frame_length().unwrap_or(0),
            partitions: listener.partitions(),
            listener,
            rows: rows.collect(),
            input: vec![vec![0.0; BEFORE]; channels],
            given: 0,
            frames: 0,
            is_finished: false,
            was_joint: false,
            work: Work {
                bands: vec![[[0.0; SLOTS]; SUBBANDS]; channels],
                audibility: vec![[[0.0; PARTS]; SUBBANDS]; channels],
                ways: vec![Vec::new(); lists],
                seconds: vec![Vec::new(); limit],
                all: Vec::new(),
                steps: Vec::new(),
            },
        })
    }

    /// Samples per channel to drop at the start of the decoded sound.
    pub fn delay(&self) -> u32 {
        bank::DELAY as u32
    }

    /// Samples per channel in a frame.
    pub fn frame_samples(&self) -> u32 {
        FRAME as u32
    }

    /// Takes interleaved samples, any number for all channels, with ±1.0 as full
    /// scale. Gives the frames that are complete, often none.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<Vec<u8>>, Error> {
        if self.is_finished {
            return Err(Error::Encode("the MP2 encoder is finished and takes no more samples".into()));
        }
        let channels = self.input.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(Error::Encode(format!(
                "{} samples can't be shared out to {channels} channels",
                samples.len()
            )));
        }
        if let Some(at) = samples.iter().position(|x| !x.is_finite()) {
            return Err(Error::Encode(format!(
                "sample {at} of the block is {}, not a number that can be encoded",
                samples[at]
            )));
        }
        for (c, channel) in self.input.iter_mut().enumerate() {
            // The largest scale factor is 2.
            channel.extend(samples.chunks_exact(channels).map(|frame| frame[c].clamp(-1.9, 1.9)));
        }
        self.given += (samples.len() / channels) as u64;
        Ok(self.code_all())
    }

    /// The rest of the frames. All frames together decode to at least
    /// [`delay`](Self::delay) samples more than were given.
    pub fn finish(&mut self) -> Vec<Vec<u8>> {
        if self.is_finished || self.given == 0 {
            return Vec::new();
        }
        self.is_finished = true;
        let all = (self.given + u64::from(self.delay())).div_ceil(FRAME as u64);
        let missing = (all - self.frames) as usize;
        for channel in &mut self.input {
            channel.resize(BEFORE + (missing - 1) * FRAME + AFTER, 0.0);
        }
        self.code_all()
    }

    fn code_all(&mut self) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut start = BEFORE;
        while self.input[0].len() >= start + AFTER {
            out.push(self.code(start));
            start += FRAME;
        }
        for channel in &mut self.input {
            channel.drain(..start - BEFORE);
        }
        out
    }

    /// Codes the frame that begins at `start` in [`Self::input`].
    fn code(&mut self, start: usize) -> Vec<u8> {
        // 144 bytes for each bit of the rate and second, on average.
        let until = |frames: u64| {
            frames * 144 * u64::from(self.settings.bit_rate) / u64::from(self.settings.sample_rate)
        };
        let length = (until(self.frames + 1) - until(self.frames)) as usize;
        self.frames += 1;
        self.header.padding = self.plain_length < length;
        let Work { bands, audibility, ways, all, .. } = &mut self.work;
        self.listener.listen(&self.input, start, audibility);
        let limit = self.rows.len();
        for (channel, (samples, bands)) in self.input.iter().zip(bands.iter_mut()).enumerate() {
            analyse(&samples[start - HISTORY..], bands);
            for (subband, &row) in self.rows.iter().enumerate() {
                avx2::run(Find {
                    samples: &bands[subband],
                    audibility: &audibility[channel][subband],
                    partitions: self.partitions[subband],
                    row,
                    all,
                    out: &mut ways[channel * limit + subband],
                });
            }
        }
        let bits = 8 * length as u32;
        // ffmpeg's reader takes the first frame for something else if the second
        // one says otherwise about the channels.
        let is_second = self.frames == 2;
        let can_join = self.input.len() == 2 && (self.was_joint || !is_second);
        if can_join {
            self.find_joint();
        }
        self.sort_steps();
        let mut best = self.share(limit, bits);
        if can_join {
            let bounds = (LOWEST_BOUND..=16).step_by(4).filter(|&bound| bound < limit);
            let joint = bounds.map(|bound| self.share(bound, bits)).min_by(|a, b| a.cost.total_cmp(&b.cost));
            if let Some(joint) = joint.filter(|joint| joint.cost < best.cost || is_second) {
                best = joint;
            }
        }
        self.was_joint = best.bound < limit;
        self.write(&best, length)
    }

    /// Finds what the upper subbands can be coded with if both channels have the
    /// samples in common.
    fn find_joint(&mut self) {
        let limit = self.rows.len();
        let Work { bands, audibility, ways, seconds, all, .. } = &mut self.work;
        for (subband, &row) in self.rows.iter().enumerate().skip(LOWEST_BOUND) {
            avx2::run(FindJoint {
                pair: Pair {
                    samples: [&bands[0][subband], &bands[1][subband]],
                    audibility: ways::of_both(audibility, subband),
                },
                partitions: self.partitions[subband],
                row,
                all,
                out: &mut ways[2 * limit + subband],
                seconds: &mut seconds[subband],
            });
        }
    }

    /// Whether a list of [`Work::ways`] is used if the channels have the subbands from
    /// `bound` on in common.
    fn is_used(&self, list: usize, bound: usize) -> bool {
        let limit = self.rows.len();
        (list < self.input.len() * limit) == (list % limit < bound)
    }

    /// Sorts all steps to better ways: first those that do the most good for a bit.
    fn sort_steps(&mut self) {
        let Work { ways, steps, .. } = &mut self.work;
        steps.clear();
        for (list, ways) in ways.iter().enumerate() {
            for (way, pair) in ways.windows(2).enumerate() {
                let bits = pair[1].bits - pair[0].bits;
                let gain = (pair[0].cost - pair[1].cost) / bits as f32;
                steps.push(Step { gain, bits, list: list as u16, way: way as u16 + 1 });
            }
        }
        steps.sort_unstable_by(|a, b| b.gain.total_cmp(&a.gain).then((a.list, a.way).cmp(&(b.list, b.way))));
    }

    /// Gives the bits of a frame to where they do the most good.
    fn share(&self, bound: usize, bits: u32) -> Shares {
        let channels = self.input.len() as u32;
        let places: u32 = self.rows.iter().enumerate().map(|(subband, row)| {
            row.len().ilog2() * if subband < bound { channels } else { 1 }
        }).sum();
        let mut left = bits - 32 - places;
        let Work { ways, steps, .. } = &self.work;
        let mut chosen = [0; LISTS];
        for step in steps {
            let way = &mut chosen[usize::from(step.list)];
            // A subband that did not get a step gets none of the next ones.
            if step.bits <= left && *way + 1 == step.way && self.is_used(step.list.into(), bound) {
                *way += 1;
                left -= step.bits;
            }
        }
        let used = ways.iter().zip(&chosen).enumerate().filter(|(list, _)| self.is_used(*list, bound));
        let cost = used.map(|(_, (ways, &way))| ways[usize::from(way)].cost).sum();
        Shares { bound, chosen, cost }
    }

    fn write(&self, shares: &Shares, length: usize) -> Vec<u8> {
        let limit = self.rows.len();
        let channels = self.input.len();
        let Work { bands, audibility, ways, seconds, .. } = &self.work;
        let Shares { bound, chosen, .. } = shares;
        let bound = *bound;
        // The way of a subband in a channel, with the scale factors of the channel.
        let way = |channel: usize, subband: usize| -> Way {
            let list = if subband < bound { channel } else { channels } * limit + subband;
            let place = usize::from(chosen[list]);
            let mut way = ways[list][place];
            if subband < bound {
                return way;
            }
            if channel == 1 {
                way.factors = seconds[subband][place];
            }
            way
        };
        let second_way = |subband| way(1, subband);
        let mut out = BitWriter::new();
        let mut bytes = self.bytes;
        bytes[2] |= u8::from(self.header.padding) << 1;
        if bound < limit {
            bytes[3] |= 1 << 6 | (bound as u8 / 4 - 1) << 4;
        }
        out.put(u32::from_be_bytes(bytes), 32);
        let own = |subband: usize| if subband < bound { channels } else { 1 };
        for (subband, row) in self.rows.iter().enumerate() {
            for channel in 0..own(subband) {
                out.put(way(channel, subband).code.into(), row.len().ilog2());
            }
        }
        let sent = |out: &mut BitWriter, put: &dyn Fn(&mut BitWriter, Way)| {
            for subband in 0..limit {
                for channel in 0..channels {
                    let way = way(channel, subband);
                    if way.steps != 0 {
                        put(out, way);
                    }
                }
            }
        };
        sent(&mut out, &|out, way| out.put(way.sharing.into(), 2));
        sent(&mut out, &|out, way| {
            for part in 0..PARTS {
                // One that is the same as the last one because it is shared.
                let is_repeated = matches!((way.sharing, part), (1 | 2, 1) | (2 | 3, 2));
                if !is_repeated {
                    out.put(way.factors[part].into(), 6);
                }
            }
        });
        // The levels of all subbands, by triplets.
        for part in 0..PARTS {
            let mut levels = vec![[0u32; PART]; channels * limit];
            for subband in 0..limit {
                for channel in 0..own(subband) {
                    let way = way(channel, subband);
                    if way.steps == 0 {
                        continue;
                    }
                    let factor = factors()[usize::from(way.factors[part])];
                    let samples: [f32; PART] = if subband < bound {
                        bands[channel][subband].as_chunks::<PART>().0[part].map(|sample| sample / factor)
                    } else {
                        let pair = Pair {
                            samples: [&bands[0][subband], &bands[1][subband]],
                            audibility: ways::of_both(audibility, subband),
                        };
                        let second = factors()[usize::from(second_way(subband).factors[part])];
                        pair.joined(part, [factor, second])
                    };
                    levels[channel * limit + subband] = samples.map(|sample| level(sample, 1.0, way.steps));
                }
            }
            for triplet in 0..PART / 3 {
                for subband in 0..limit {
                    for channel in 0..own(subband) {
                        let steps = way(channel, subband).steps;
                        if steps == 0 {
                            continue;
                        }
                        let levels = &levels[channel * limit + subband][3 * triplet..][..3];
                        let bits = ways::sample_bits(steps) * 3 / SLOTS as u32;
                        if matches!(steps, 3 | 5 | 9) {
                            // Three in one number, the first one in the lowest digit.
                            out.put(levels[0] + steps * (levels[1] + steps * levels[2]), bits);
                        } else {
                            levels.iter().for_each(|&level| out.put(level, bits / 3));
                        }
                    }
                }
            }
        }
        let mut frame = out.finish();
        debug_assert!(frame.len() <= length, "{} of {length}", frame.len());
        frame.resize(length, 0);
        frame
    }
}
