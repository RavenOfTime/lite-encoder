//! An Opus encoder of our own, the counterpart of
//! [`OpusDecoder`](super::OpusDecoder) and sharing its tables and its bit
//! allocation. It writes the CELT layer of RFC 6716, which is made for music and
//! for all sound from about 48 kb/s up; there is no SILK layer for speech at low
//! rates yet.
//!
//! The parts that the format fixes follow the source code in the RFC, whose
//! copyright notice and licence are in `NOTICE` next to the parent module; each
//! says so. The choices that the format leaves to the encoder are our own.

mod bands;
mod budget;
mod celt;
mod ear;
mod energy;
mod framing;
mod mdct;
mod pitch;
mod pvq;
mod range;
mod rate;
mod resolution;
mod stereo;
mod transient;

use celt::{CeltEncoder, Prepared};
use range::MAX_BYTES;
use rate::{VariableRate, SILENT_BYTES};

use super::decoder::channel_order;
use super::head::OpusHead;
use crate::Error;

/// What a packet holds. Longer frames cost fewer bits for the same quality, shorter
/// ones have less delay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpusFrame {
    Ms2_5,
    Ms5,
    Ms10,
    /// The most a CELT frame can hold, and the best choice for files.
    #[default]
    Ms20,
    /// Two frames of 20 ms.
    Ms40,
    /// Three frames of 20 ms.
    Ms60,
}

impl OpusFrame {
    /// Samples per channel at 48 kHz in a packet.
    pub fn samples(self) -> usize {
        match self {
            OpusFrame::Ms2_5 => 120,
            OpusFrame::Ms5 => 240,
            OpusFrame::Ms10 => 480,
            OpusFrame::Ms20 => 960,
            OpusFrame::Ms40 => 1920,
            OpusFrame::Ms60 => 2880,
        }
    }

    /// CELT frames in a packet.
    fn count(self) -> usize {
        self.samples().div_ceil(960)
    }
}

/// What the bit rate means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpusMode {
    /// Every packet has the same size.
    Constant,
    /// The rate holds on average, over some ten seconds. Frames that are hard to
    /// code get more than others, and silence next to nothing.
    #[default]
    Variable,
}

/// How hard the encoder looks for the best division of its bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpusComplexity {
    Fast,
    #[default]
    Normal,
    Slow,
}

impl OpusComplexity {
    /// How many bands are tried for each boost.
    fn effort(self) -> usize {
        match self {
            OpusComplexity::Fast => 0,
            OpusComplexity::Normal => 2,
            OpusComplexity::Slow => 6,
        }
    }
}

/// How to encode. The input is always at 48 kHz; `crate::audio` resamples.
#[derive(Debug, Clone, PartialEq)]
pub struct OpusSettings {
    /// 1 to 8, in the order that [`OpusDecoder`](super::OpusDecoder) gives them.
    pub channels: u8,
    /// Bits per second, all channels together, counting whole packets but not what
    /// a container adds. Rates above what the format can hold, 510 kb/s for each
    /// channel or pair with frames of 20 ms, are lowered to that.
    pub bitrate: u32,
    pub mode: OpusMode,
    pub frame: OpusFrame,
    pub complexity: OpusComplexity,
}

/// One encoded packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusPacket {
    pub data: Vec<u8>,
    /// Samples per channel at 48 kHz.
    pub samples: u32,
    /// The state a decoder must end in, see
    /// [`OpusDecoder::final_range`](super::OpusDecoder::final_range).
    pub final_range: u32,
}

/// Samples per channel at 48 kHz that a player drops from the start. The CELT
/// layer needs 120 for the first block's overlap; 192 more keep the timing that a
/// SILK layer would need.
const PRE_SKIP: u16 = 312;

/// The input channels that go into one stream: a pair or a single one.
struct Stream {
    inputs: Vec<usize>,
    encoder: CeltEncoder,
}

/// Encodes one track.
pub struct OpusEncoder {
    settings: OpusSettings,
    /// Pairs come first.
    streams: Vec<Stream>,
    rate: VariableRate,
    /// Samples given but not yet encoded, by channel.
    pending: Vec<Vec<f32>>,
    /// Samples per channel given so far, and encoded so far.
    given: u64,
    encoded: u64,
    finished: bool,
}

/// Which channels are coded together, in this crate's order: those left and right
/// of the listener in pairs.
fn pairs(channels: usize) -> &'static [[usize; 2]] {
    match channels {
        1 => &[],
        2 | 3 => &[[0, 1]],
        4 => &[[0, 1], [2, 3]],
        5 => &[[0, 1], [3, 4]],
        6 => &[[0, 1], [4, 5]],
        7 => &[[0, 1], [5, 6]],
        _ => &[[0, 1], [4, 5], [6, 7]],
    }
}

impl OpusEncoder {
    pub fn new(settings: OpusSettings) -> Result<Self, Error> {
        let channels = usize::from(settings.channels);
        if !(1..=8).contains(&channels) {
            return Err(refused(&format!("cannot have {channels} channels")));
        }
        let pairs = pairs(channels);
        let single = (0..channels).filter(|channel| !pairs.as_flattened().contains(channel));
        let inputs = pairs.iter().map(|pair| pair.to_vec()).chain(single.map(|i| vec![i]));
        let streams: Vec<Stream> = inputs
            .map(|inputs| Stream { encoder: CeltEncoder::new(inputs.len()), inputs })
            .collect();
        packet_bytes(&settings, streams.len())?;
        // Decoding starts 312 samples before the sound, of which the overlap needs
        // no samples of its own.
        let lead = usize::from(PRE_SKIP);
        Ok(OpusEncoder {
            streams,
            rate: VariableRate::new(per_bin(&settings)),
            pending: vec![vec![0.0; lead - 120]; channels],
            given: 0,
            encoded: 0,
            finished: false,
            settings,
        })
    }

    /// The setup data: `OpusHead`, which `to_bytes` turns into Matroska's and
    /// WebM's `CodecPrivate`.
    pub fn head(&self) -> OpusHead {
        let channels = self.settings.channels;
        // The place of each channel among the decoded ones. The table is in Vorbis's
        // order.
        let coded: Vec<usize> =
            self.streams.iter().flat_map(|stream| stream.inputs.iter().copied()).collect();
        let mut mapping = vec![0; usize::from(channels)];
        for (place, &channel) in coded.iter().enumerate() {
            let vorbis = match channel_order(channels) {
                Some(order) => usize::from(order[channel]),
                None => channel,
            };
            mapping[vorbis] = place as u8;
        }
        OpusHead {
            version: 1,
            channels,
            pre_skip: PRE_SKIP,
            input_sample_rate: 48_000,
            output_gain: 0,
            mapping_family: u8::from(channels > 2),
            streams: self.streams.len() as u8,
            coupled_streams: pairs(usize::from(channels)).len() as u8,
            mapping,
        }
    }

    /// Changes the rate from the next packet on.
    pub fn set_bitrate(&mut self, bitrate: u32) -> Result<(), Error> {
        let settings = OpusSettings {
            bitrate,
            ..self.settings.clone()
        };
        packet_bytes(&settings, self.streams.len())?;
        self.rate = VariableRate::new(per_bin(&settings));
        self.settings = settings;
        Ok(())
    }

    /// Takes interleaved samples at 48 kHz, 1.0 being full scale, and returns the
    /// packets that are ready. Louder samples are allowed; NaN and infinity are
    /// errors, and so is half a frame of samples. After an error nothing was taken.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<OpusPacket>, Error> {
        if self.finished {
            return Err(refused("is finished"));
        }
        let channels = self.pending.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(refused(&format!(
                "got {} samples, which are not whole frames of {channels} channels",
                samples.len()
            )));
        }
        for part in samples.chunks(256) {
            // Looking at all of them is quicker than stopping at the first bad one.
            if part.iter().fold(true, |finite, sample| finite & sample.is_finite()) {
                continue;
            }
            if let Some(bad) = part.iter().find(|sample| !sample.is_finite()) {
                return Err(refused(&format!("got a sample that is {bad}")));
            }
        }
        for (i, pending) in self.pending.iter_mut().enumerate() {
            pending.extend(samples.chunks_exact(channels).map(|frame| frame[i]));
        }
        self.given += (samples.len() / channels) as u64;
        self.drain()
    }

    /// The last packets, with [`padding`](Self::padding) samples of silence at the
    /// end. None at all if there never was a sample.
    pub fn finish(&mut self) -> Result<Vec<OpusPacket>, Error> {
        if self.finished {
            return Err(refused("is finished"));
        }
        self.finished = true;
        if self.given == 0 {
            return Ok(Vec::new());
        }
        let size = self.settings.frame.samples() as u64;
        let missing = (self.needed().next_multiple_of(size) - self.encoded) as usize;
        for pending in &mut self.pending {
            pending.resize(missing, 0.0);
        }
        self.drain()
    }

    /// Samples per channel that the decoder gives after the end of the sound, once
    /// the encoder is finished: a container's end trim (`DiscardPadding`).
    pub fn padding(&self) -> u64 {
        self.encoded.saturating_sub(self.needed())
    }

    /// Samples per channel that the packets must hold in all.
    fn needed(&self) -> u64 {
        self.given + u64::from(PRE_SKIP)
    }

    /// Encodes all whole packets of `pending`.
    fn drain(&mut self) -> Result<Vec<OpusPacket>, Error> {
        let size = self.settings.frame.samples();
        let bytes = packet_bytes(&self.settings, self.streams.len())?;
        let ready = self.pending[0].len() / size;
        let packets = (0..ready).map(|packet| self.encode_packet(packet * size, bytes)).collect();
        for pending in &mut self.pending {
            pending.drain(..ready * size);
        }
        self.encoded += (ready * size) as u64;
        packets
    }

    /// Encodes the packet that starts at `start` of `pending`. It has `bytes` bytes,
    /// or as many on average.
    fn encode_packet(&mut self, start: usize, bytes: usize) -> Result<OpusPacket, Error> {
        let count = self.settings.frame.count();
        let size = self.settings.frame.samples() / count;
        let per_bin = per_bin(&self.settings);
        // By stream, then by time.
        let mut frames: Vec<Prepared> = Vec::with_capacity(self.streams.len() * count);
        for stream in &mut self.streams {
            for i in 0..count {
                let samples = start + i * size..start + (i + 1) * size;
                let input: [&[f32]; 2] = std::array::from_fn(|i| match stream.inputs.get(i) {
                    Some(&channel) => &self.pending[channel][samples.clone()],
                    None => &[],
                });
                frames.push(stream.encoder.prepare(&input[..stream.inputs.len()], per_bin));
            }
        }

        let headers = framing::most_header_bytes(self.streams.len(), count);
        let sizes = match self.settings.mode {
            OpusMode::Constant => {
                let mut sizes = rate::divide(&frames, bytes - headers);
                framing::fill(&mut sizes, count, bytes);
                sizes
            }
            OpusMode::Variable => self.rate.sizes(&frames, count, bytes - headers),
        };

        let mut data = Vec::with_capacity(headers + sizes.iter().sum::<usize>());
        let mut final_range = 0;
        let mut frames = frames.into_iter().zip(sizes);
        let last = self.streams.len() - 1;
        let effort = self.settings.complexity.effort();
        for (number, stream) in self.streams.iter_mut().enumerate() {
            let mut written = Vec::with_capacity(count);
            let mut state = 0;
            for (frame, bytes) in frames.by_ref().take(count) {
                let frame = stream
                    .encoder
                    .write(frame, bytes, effort)
                    .ok_or_else(|| refused("wrote more than a frame holds"))?;
                state = frame.final_range;
                written.push(frame.data);
            }
            // Several streams' states are combined as the decoder does it.
            final_range ^= state;
            framing::pack(&mut data, stream.inputs.len() == 2, size, &written, number == last);
        }
        Ok(OpusPacket {
            data,
            samples: self.settings.frame.samples() as u32,
            final_range,
        })
    }
}

/// About how many bits there are for each bin of each channel.
fn per_bin(settings: &OpusSettings) -> f32 {
    settings.bitrate as f32 / (48_000.0 * f32::from(settings.channels))
}

/// The size of a packet at a constant rate, and the average at a variable one.
fn packet_bytes(settings: &OpusSettings, streams: usize) -> Result<usize, Error> {
    let samples = settings.frame.samples() as u64;
    let count = settings.frame.count();
    let bytes = (u64::from(settings.bitrate) * samples + 192_000) / 384_000;
    let bytes = (bytes as usize).min(MAX_BYTES * count * streams);
    if bytes < framing::most_header_bytes(streams, count) + SILENT_BYTES * count * streams {
        return Err(refused(&format!(
            "cannot work at {} bits per second with packets of {samples} samples",
            settings.bitrate
        )));
    }
    Ok(bytes)
}

fn refused(what: &str) -> Error {
    Error::Encode(format!("the Opus encoder {what}"))
}
