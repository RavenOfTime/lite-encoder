//! Converting a sound track: decoded, cut to what is meant to be heard,
//! mixed to other channels, resampled and encoded again.
//!
//! This is the only place in `liteenc` that knows which sound can be decoded
//! and made. A new decoder is one more [`SoundDecoder`] variant and its arms,
//! a new encoder one more [`SoundEncoder`] variant and its arms.

use std::ops::Range;
use std::time::Duration;

use lite_encoder::audio::format::{self, ByteOrder, Dither, Quantizer, SampleFormat, SampleWriter};
use lite_encoder::audio::{
    decoded_rate, frames_to_time, packet_frames, AudioBuffer, ChannelLayout, Mixer, Resampler,
    SampleClock, Step, MAX_RATE, MIN_RATE,
};
use lite_encoder::codec::aac::AacDecoder;
use lite_encoder::codec::flac::decoder::update_md5;
use lite_encoder::codec::flac::encoder::BLOCK_SIZE;
use lite_encoder::codec::flac::md5::Md5;
use lite_encoder::codec::flac::{
    crc, frame, metadata, FlacEncoder, FlacReader, PcmBlock, StreamInfo,
};
use lite_encoder::codec::mp3::{FrameHeader, Mp3Decoder};
use lite_encoder::codec::opus::OpusDecoder;
use lite_encoder::demux::{flac, Audible};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::Trim;
use lite_encoder::probe::Container;
use lite_encoder::{registry, Error};

use crate::args::{CodecSpec, SampleSize, TranscodeArgs};
use crate::run::{check_writable, Failure};

/// Samples per channel made at a time where silence fills a gap.
const SILENCE_BLOCK: u64 = 4096;

// ---------------------------------------------------------------- choosing --

/// The codec that sound from `track` gets in `container`: `None` to copy it.
pub fn target_codec(
    args: &TranscodeArgs,
    container: Container,
    track: &Track,
) -> Result<Option<Codec>, Failure> {
    // What a file that holds one kind of sound gets when nothing is named.
    let usual = match container {
        Container::Wav => Some(Codec::Pcm(SampleFormat::S16)),
        Container::Flac => Some(Codec::Flac),
        _ => None,
    };
    let codec = match (args.audio, args.sound_change()) {
        (Some(CodecSpec::To(codec)), _) => codec,
        (None, Some(flag)) => match usual {
            Some(codec) => codec,
            None if registry::can_write(container, Codec::Flac) => {
                return Err(Failure::usage(format!(
                    "`{flag}` changes the sound, so it needs a codec for it: add -c:a flac"
                )));
            }
            None => {
                return Err(Failure::unsupported(format!(
                    "`{flag}` changes the sound, and this build has no encoder for the sound \
                     that a {container} file holds"
                )));
            }
        },
        (None, None) if !registry::can_write(container, track.codec) && usual.is_some() => {
            usual.expect("just checked")
        }
        (None | Some(CodecSpec::Copy), _) => {
            if container == Container::WebM && track.codec == Codec::Aac {
                return Err(Failure::unsupported(
                    "WebM cannot hold aac audio; write to a .mkv file to keep the sound, \
                     or add -an to leave it out",
                ));
            }
            check_writable(container, track.codec)?;
            return Ok(None);
        }
        (Some(CodecSpec::RawVideo), _) => unreachable!("only -c:v takes rawvideo"),
    };
    if !SoundEncoder::CODECS.contains(&codec) {
        return Err(Failure::unsupported(format!(
            "no {} encoder in this build; sound can be copied or become {}",
            codec.name(),
            codec_names(SoundEncoder::CODECS)
        )));
    }
    check_writable(container, codec)?;
    if let Some(rate) = args.sample_rate.filter(|rate| !(MIN_RATE..=MAX_RATE).contains(rate)) {
        return Err(Failure::unsupported(format!(
            "`-ar` takes {MIN_RATE} to {MAX_RATE} Hz, not {rate}"
        )));
    }
    if let Some(channels) = args.channels {
        layout_for(channels)?;
    }
    Ok(Some(codec))
}

pub fn codec_names(codecs: &[Codec]) -> String {
    let names: Vec<&str> = codecs.iter().map(|codec| codec.name()).collect();
    names.join(" ")
}

fn layout_for(channels: u8) -> Result<ChannelLayout, Failure> {
    ChannelLayout::for_channels(u16::from(channels)).ok_or_else(|| {
        Failure::unsupported(format!(
            "this build handles sound of 1 to 8 channels, not {channels}"
        ))
    })
}

/// The WAV speaker mask of `layout`, when it is not the usual one for that
/// many channels.
fn unusual_mask(layout: ChannelLayout) -> Option<u32> {
    let usual = ChannelLayout::for_channels(layout.channels() as u16);
    (usual != Some(layout)).then(|| layout.mask())
}

// ---------------------------------------------------------------- decoding --

/// The decoder for one sound track.
pub enum SoundDecoder {
    Aac(Box<AacDecoder>),
    Mpeg(Box<Mp3Decoder>),
    Opus(Box<OpusDecoder>),
    Flac {
        /// What a FLAC file with a single frame has in front of it.
        head: Vec<u8>,
        bits: u8,
        layout: Option<ChannelLayout>,
    },
    Pcm {
        format: SampleFormat,
        layout: ChannelLayout,
        rate: u32,
    },
}

impl SoundDecoder {
    /// The codecs [`SoundDecoder::new`] takes.
    pub const CODECS: &'static [Codec] = &[
        Codec::Aac,
        Codec::Mp3,
        Codec::Mp2,
        Codec::Opus,
        Codec::Flac,
        Codec::Pcm(SampleFormat::U8),
        Codec::Pcm(SampleFormat::S16),
        Codec::Pcm(SampleFormat::S24),
        Codec::Pcm(SampleFormat::S32),
        Codec::Pcm(SampleFormat::F32),
        Codec::Pcm(SampleFormat::F64),
    ];

    pub fn new(track: &Track) -> Result<Self, Failure> {
        let &TrackKind::Audio {
            sample_rate,
            channels,
        } = &track.kind
        else {
            unreachable!("only sound tracks are given to a sound decoder")
        };
        let setup = &track.extra_data;
        Ok(match track.codec {
            Codec::Aac => {
                SoundDecoder::Aac(Box::new(AacDecoder::new(setup).map_err(Failure::from_input)?))
            }
            Codec::Mp3 | Codec::Mp2 => SoundDecoder::Mpeg(Box::default()),
            Codec::Opus => {
                SoundDecoder::Opus(Box::new(OpusDecoder::new(setup).map_err(Failure::from_input)?))
            }
            Codec::Flac => {
                // Each packet is decoded as a file of its own, which has no
                // total to compare with.
                let info = StreamInfo {
                    total_samples: 0,
                    md5: [0; 16],
                    ..metadata::read(setup).map_err(Failure::from_input)?.stream_info
                };
                info.check_supported().map_err(Failure::from_input)?;
                SoundDecoder::Flac {
                    head: flac::setup_data(&info, None),
                    bits: info.bits_per_sample,
                    layout: flac::speaker_mask(setup)
                        .and_then(ChannelLayout::from_mask)
                        .filter(|layout| layout.channels() == usize::from(info.channels)),
                }
            }
            Codec::Pcm(format) => SoundDecoder::Pcm {
                format,
                layout: match setup.first_chunk() {
                    Some(&mask) => ChannelLayout::from_mask(u32::from_le_bytes(mask))
                        .filter(|layout| layout.channels() == usize::from(channels)),
                    None => None,
                }
                .map_or_else(|| layout_for(channels), Ok)?,
                rate: sample_rate,
            },
            other => {
                return Err(Failure::unsupported(format!(
                    "cannot decode {}; this build decodes {}",
                    other.name(),
                    codec_names(Self::CODECS)
                )));
            }
        })
    }

    fn decode(&mut self, packet: &[u8]) -> Result<AudioBuffer, Error> {
        let from_planes = |planes: &[Vec<f32>], rate| {
            let layout = u16::try_from(planes.len())
                .ok()
                .and_then(ChannelLayout::for_channels)
                .ok_or_else(|| {
                    Error::Decode(format!("sound of {} channels is not supported", planes.len()))
                })?;
            AudioBuffer::from_planes(planes, layout, rate, Duration::ZERO)
        };
        match self {
            SoundDecoder::Aac(decoder) => decoder.decode(packet)?.try_into(),
            SoundDecoder::Mpeg(decoder) => {
                let planes = decoder.decode(packet)?;
                let rate = FrameHeader::parse(packet).map_or(0, |header| header.sample_rate);
                from_planes(&planes, rate)
            }
            SoundDecoder::Opus(decoder) => {
                from_planes(&decoder.decode(packet)?.channels, OPUS_RATE)
            }
            SoundDecoder::Flac { head, layout, .. } => {
                let file = [head, packet].concat();
                let block = FlacReader::new(&file)?
                    .next_block()?
                    .ok_or_else(|| Error::Decode("the FLAC packet is empty".into()))?;
                let mut buffer = AudioBuffer::try_from(&block)?;
                if let Some(layout) = layout.filter(|l| l.channels() == buffer.layout.channels()) {
                    buffer.layout = layout;
                }
                Ok(buffer)
            }
            SoundDecoder::Pcm {
                format,
                layout,
                rate,
            } => {
                let mut buffer = AudioBuffer::empty(*layout, *rate);
                format::read(packet, *format, ByteOrder::Little, &mut buffer.samples)?;
                if !buffer.samples.len().is_multiple_of(layout.channels()) {
                    return Err(Error::Decode("a packet ends between two channels".into()));
                }
                Ok(buffer)
            }
        }
    }

    /// Packets are missing in front of the next one.
    fn note_gap(&mut self) {
        if let SoundDecoder::Mpeg(decoder) = self {
            decoder.note_gap();
        }
    }

    /// Bits in a sample of the source, when they are whole numbers.
    fn bits(&self) -> Option<u8> {
        match self {
            SoundDecoder::Flac { bits, .. } => Some(*bits),
            SoundDecoder::Pcm { format, .. } if !format.is_float() => {
                Some(format.bytes() as u8 * 8)
            }
            _ => None,
        }
    }
}

/// Every Opus decoder's output rate.
const OPUS_RATE: u32 = 48_000;

/// What a track decodes to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceFormat {
    layout: ChannelLayout,
    rate: u32,
}

/// Decodes the first packets of a track until one of them shows what the
/// sound is like.
pub struct Sample {
    decoder: SoundDecoder,
    format: Option<SourceFormat>,
    error: Option<Error>,
}

impl Sample {
    pub fn new(track: &Track) -> Result<Self, Failure> {
        Ok(Sample {
            decoder: SoundDecoder::new(track)?,
            format: None,
            error: None,
        })
    }

    pub fn add(&mut self, packet: &Packet) {
        if self.format.is_some() {
            return;
        }
        match self.decoder.decode(&packet.data) {
            Ok(buffer) => {
                self.format = Some(SourceFormat {
                    layout: buffer.layout,
                    rate: buffer.sample_rate,
                });
            }
            Err(error) => {
                self.error.get_or_insert(error);
            }
        }
    }

    /// The format. A track that has packets but never decoded any is a
    /// failure; one without packets is what its container says.
    pub fn finish(self, track: &Track) -> Result<SourceFormat, Failure> {
        match (self.format, self.error) {
            (Some(format), _) => Ok(format),
            (None, Some(error)) => Err(Failure::from_input(error)),
            (None, None) => {
                let TrackKind::Audio { channels, .. } = track.kind else {
                    unreachable!("only sound tracks are given to a sound decoder")
                };
                Ok(SourceFormat {
                    layout: layout_for(channels)?,
                    rate: decoded_rate(track),
                })
            }
        }
    }
}

// ---------------------------------------------------------------- encoding --

/// A packet of encoded sound, and how many samples per channel it holds.
struct Encoded {
    data: Vec<u8>,
    samples: u64,
}

/// The encoder for one sound track.
pub enum SoundEncoder {
    Flac(Box<FlacPackets>),
    Pcm {
        format: SampleFormat,
        layout: ChannelLayout,
        writer: SampleWriter,
    },
}

impl SoundEncoder {
    /// The codecs [`SoundEncoder::new`] takes.
    pub const CODECS: &'static [Codec] = &[
        Codec::Flac,
        Codec::Pcm(SampleFormat::U8),
        Codec::Pcm(SampleFormat::S16),
        Codec::Pcm(SampleFormat::S24),
        Codec::Pcm(SampleFormat::S32),
        Codec::Pcm(SampleFormat::F32),
        Codec::Pcm(SampleFormat::F64),
    ];

    /// `source_bits` is the size of the source's samples if they are whole
    /// numbers.
    fn new(
        codec: Codec,
        layout: ChannelLayout,
        rate: u32,
        size: Option<SampleSize>,
        source_bits: Option<u8>,
    ) -> Result<Self, Error> {
        Ok(match codec {
            Codec::Pcm(format) => SoundEncoder::Pcm {
                format,
                layout,
                writer: SampleWriter::new(format, ByteOrder::Little, Dither::None),
            },
            Codec::Flac => {
                let bits = match (size, source_bits) {
                    (Some(SampleSize::S16), _) | (None, Some(..=16)) => 16,
                    (Some(SampleSize::S32), _) | (None, _) => 24,
                };
                SoundEncoder::Flac(Box::new(FlacPackets::new(layout, rate, bits)?))
            }
            other => unreachable!("target_codec refuses {}", other.name()),
        })
    }

    /// The setup data for the output track, as far as it is known now. Final
    /// after [`Self::finish`].
    fn setup_data(&self) -> Vec<u8> {
        match self {
            SoundEncoder::Flac(encoder) => encoder.setup_data(),
            SoundEncoder::Pcm { layout, .. } => layout.mask().to_le_bytes().to_vec(),
        }
    }

    /// What a player has to leave out at both ends of the packets. The start
    /// is known from the beginning, the end after [`Self::finish`]. Lossless
    /// codecs have no such samples.
    fn trim(&self) -> Trim {
        match self {
            SoundEncoder::Flac(_) | SoundEncoder::Pcm { .. } => Trim::default(),
        }
    }

    /// Take in interleaved samples, and append the packets they complete.
    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        match self {
            SoundEncoder::Flac(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Pcm {
                layout, writer, ..
            } => {
                if !samples.is_empty() {
                    let mut data = Vec::new();
                    writer.write(samples, &mut data);
                    packets.push(Encoded {
                        data,
                        samples: (samples.len() / layout.channels()) as u64,
                    });
                }
                Ok(())
            }
        }
    }

    /// Append the packets that are left.
    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        match self {
            SoundEncoder::Flac(encoder) => encoder.finish(packets),
            SoundEncoder::Pcm { .. } => Ok(()),
        }
    }

    fn codec(&self) -> Codec {
        match self {
            SoundEncoder::Flac(_) => Codec::Flac,
            SoundEncoder::Pcm { format, .. } => Codec::Pcm(*format),
        }
    }
}

/// Makes FLAC frames one at a time.
///
/// The library's encoder gives a whole file at the end. So every frame here
/// is made as a file of its own, and then gets its number in the stream.
pub struct FlacPackets {
    layout: ChannelLayout,
    quantizer: Quantizer,
    /// Interleaved samples that don't fill a block yet.
    pending: Vec<i32>,
    md5: Md5,
    info: StreamInfo,
    /// Frames so far.
    frames: u64,
}

impl FlacPackets {
    fn new(layout: ChannelLayout, rate: u32, bits: u8) -> Result<Self, Error> {
        Ok(FlacPackets {
            layout,
            quantizer: Quantizer::new(u32::from(bits), Dither::None)?,
            pending: Vec::new(),
            md5: Md5::new(),
            info: StreamInfo {
                min_block_size: BLOCK_SIZE as u16,
                max_block_size: BLOCK_SIZE as u16,
                min_frame_size: 0,
                max_frame_size: 0,
                sample_rate: rate,
                channels: layout.channels() as u8,
                bits_per_sample: bits,
                total_samples: 0,
                md5: [0; 16],
            },
            frames: 0,
        })
    }

    fn setup_data(&self) -> Vec<u8> {
        flac::setup_data(&self.info, unusual_mask(self.layout))
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        self.pending.extend(samples.iter().map(|&sample| self.quantizer.quantize(sample)));
        let block = BLOCK_SIZE * self.layout.channels();
        let mut done = 0;
        while self.pending.len() - done >= block {
            let samples = self.pending[done..done + block].to_vec();
            packets.push(self.frame(samples)?);
            done += block;
        }
        self.pending.drain(..done);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        if !self.pending.is_empty() {
            let samples = std::mem::take(&mut self.pending);
            packets.push(self.frame(samples)?);
        }
        self.info.md5 = std::mem::take(&mut self.md5).finish();
        Ok(())
    }

    fn frame(&mut self, samples: Vec<i32>) -> Result<Encoded, Error> {
        let info = &mut self.info;
        update_md5(&mut self.md5, &samples, info.bits_per_sample);
        let block = PcmBlock {
            samples,
            channels: u16::from(info.channels),
            sample_rate: info.sample_rate,
            bits_per_sample: info.bits_per_sample,
        };
        let mut encoder =
            FlacEncoder::new(block.channels, block.sample_rate, block.bits_per_sample)?;
        encoder.push(&block)?;
        let file = encoder.finish()?;
        let first = &file[metadata::read(&file)?.frames_start..];
        let header = frame::parse_header(first)?;
        let mut data = Vec::with_capacity(first.len() + 8);
        frame::write_header(
            self.frames,
            header.block_size,
            info.sample_rate,
            header.channels,
            info.bits_per_sample,
            &mut data,
        );
        // All of the frame but its header and its checksum.
        data.extend_from_slice(&first[header.len..first.len() - 2]);
        data.extend_from_slice(&crc::crc16(&data).to_be_bytes());

        let size = data.len() as u32;
        info.min_frame_size = if self.frames == 0 { size } else { info.min_frame_size.min(size) };
        info.max_frame_size = info.max_frame_size.max(size);
        info.total_samples += u64::from(header.block_size);
        self.frames += 1;
        Ok(Encoded {
            data,
            samples: u64::from(header.block_size),
        })
    }
}

// -------------------------------------------------------------- converting --

/// From the source's channels and rate to the output's.
struct Chain {
    /// Fewer channels are mixed before the rate is changed, and more after:
    /// less work, and the same sound.
    before: Option<Mixer>,
    resampler: Option<Resampler>,
    after: Option<Mixer>,
    mixed: Vec<f32>,
    resampled: Vec<f32>,
}

impl Chain {
    fn new(from: SourceFormat, to: SourceFormat) -> Result<Self, Error> {
        let mixer = (from.layout != to.layout).then(|| Mixer::new(from.layout, to.layout));
        let fewer = to.layout.channels() <= from.layout.channels();
        let channels = to.layout.channels().min(from.layout.channels()) as u16;
        let (before, after) = if fewer { (mixer, None) } else { (None, mixer) };
        Ok(Chain {
            before,
            resampler: (from.rate != to.rate)
                .then(|| Resampler::new(channels, from.rate, to.rate))
                .transpose()?,
            after,
            mixed: Vec::new(),
            resampled: Vec::new(),
        })
    }

    /// Convert interleaved samples and append what is ready to `output`.
    fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) -> Result<(), Error> {
        let mut samples = samples;
        if let Some(mixer) = &self.before {
            self.mixed.clear();
            mixer.process(samples, &mut self.mixed)?;
            samples = &self.mixed;
        }
        if let Some(resampler) = &mut self.resampler {
            self.resampled.clear();
            resampler.process(samples, &mut self.resampled);
            samples = &self.resampled;
        }
        mix(self.after.as_ref(), samples, output)
    }

    /// Append what still waits for later samples.
    fn flush(&mut self, output: &mut Vec<f32>) -> Result<(), Error> {
        self.resampled.clear();
        if let Some(resampler) = &mut self.resampler {
            resampler.flush(&mut self.resampled);
        }
        mix(self.after.as_ref(), &self.resampled, output)
    }
}

fn mix(mixer: Option<&Mixer>, samples: &[f32], output: &mut Vec<f32>) -> Result<(), Error> {
    match mixer {
        Some(mixer) => mixer.process(samples, output),
        None => {
            output.extend_from_slice(samples);
            Ok(())
        }
    }
}

/// Packets that could not be decoded, and were replaced by silence.
#[derive(Default)]
pub struct Damage {
    packets: u64,
    /// The track, time and reason of the first.
    first: Option<(TrackId, Duration, String)>,
}

impl Damage {
    fn add(&mut self, packet: &Packet, error: &Error) {
        self.packets += 1;
        self.first
            .get_or_insert_with(|| (packet.track, packet.pts, error.to_string()));
    }

    /// One line for all of them, if there were any.
    pub fn warning(&self) -> Option<String> {
        let (track, time, reason) = self.first.as_ref()?;
        let (packets, are) = match self.packets {
            1 => ("1 packet of sound".into(), "was"),
            n => (format!("{n} packets of sound"), "were"),
        };
        Some(format!(
            "{packets} could not be decoded and {are} replaced by silence; the first, in track \
             {} at {:.3} s: {reason}",
            track.0,
            time.as_secs_f64()
        ))
    }
}

/// Takes finished packets.
pub type Sink<'a> = dyn FnMut(Packet, Option<u32>) -> Result<(), Failure> + 'a;

/// One sound track on its way from packets to packets.
pub struct SoundStage {
    track: Track,
    decoder: SoundDecoder,
    source: SourceFormat,
    audible: Audible,
    /// Counts the source's samples, from the first packet's time.
    clock: Option<SampleClock>,
    /// The numbers of the samples that are heard.
    heard: Range<u64>,
    /// How long the last good packet was.
    usual: u64,
    chain: Chain,
    encoder: SoundEncoder,
    /// Samples that the chain is done with.
    ready: Vec<f32>,
    output_rate: u32,
    /// When the first sample that is heard comes.
    start: Option<Duration>,
    /// Samples per channel in the packets so far.
    written: u64,
}

impl SoundStage {
    pub fn new(
        track: &Track,
        source: SourceFormat,
        audible: Audible,
        codec: Codec,
        args: &TranscodeArgs,
    ) -> Result<Self, Failure> {
        let target = SourceFormat {
            layout: match args.channels {
                Some(n) if usize::from(n) != source.layout.channels() => layout_for(n)?,
                _ => source.layout,
            },
            rate: args.sample_rate.unwrap_or(source.rate),
        };
        let decoder = SoundDecoder::new(track)?;
        let bits = decoder.bits();
        Ok(SoundStage {
            track: track.clone(),
            decoder,
            source,
            audible,
            clock: None,
            heard: 0..u64::MAX,
            usual: 0,
            chain: Chain::new(source, target)?,
            encoder: SoundEncoder::new(codec, target.layout, target.rate, args.sample_size, bits)?,
            ready: Vec::new(),
            output_rate: target.rate,
            start: None,
            written: 0,
        })
    }

    /// The track as it goes into the output. Its setup data is only final
    /// after [`Self::finish`].
    pub fn output_track(&self) -> Track {
        let encoder = &self.encoder;
        Track {
            id: self.track.id,
            codec: encoder.codec(),
            kind: TrackKind::Audio {
                sample_rate: self.output_rate,
                channels: match encoder {
                    SoundEncoder::Flac(encoder) => encoder.layout,
                    SoundEncoder::Pcm { layout, .. } => *layout,
                }
                .channels() as u8,
            },
            extra_data: encoder.setup_data(),
        }
    }

    /// Samples per channel that the encoder puts in front of the sound. The
    /// packets' times are early by as much.
    pub fn delay(&self) -> u32 {
        self.encoder.trim().start
    }

    /// How long [`Self::delay`] is.
    pub fn delay_time(&self) -> Duration {
        frames_to_time(u64::from(self.delay()), self.output_rate)
    }

    /// Convert the track's next packet.
    pub fn push(
        &mut self,
        packet: &Packet,
        damage: &mut Damage,
        sink: &mut Sink,
    ) -> Result<(), Failure> {
        let clock = self.clock.get_or_insert_with(|| {
            let clock = SampleClock::new(self.source.rate, packet.pts);
            let number = |time| u64::try_from(clock.sample_at(time)).unwrap_or(0);
            self.heard = number(self.audible.from)..self.audible.to.map_or(u64::MAX, number);
            clock
        });
        let repeated = match clock.step(packet.pts) {
            Step::Next => 0,
            Step::Gap(missing) => {
                self.decoder.note_gap();
                self.silence(missing, sink)?;
                0
            }
            Step::Overlap(repeated) => repeated,
        };
        match self.decode(packet) {
            Ok(samples) => {
                let channels = self.source.layout.channels();
                self.usual = (samples.len() / channels) as u64;
                let repeated = repeated.min(self.usual) as usize;
                self.sound(&samples[repeated * channels..], sink)
            }
            Err(error) => {
                damage.add(packet, &error);
                let length =
                    packet_frames(&self.track, &packet.data).map_or(self.usual, u64::from);
                self.silence(length.saturating_sub(repeated), sink)
            }
        }
    }

    /// The samples of a packet, in the source's layout.
    fn decode(&mut self, packet: &Packet) -> Result<Vec<f32>, Error> {
        let buffer = self.decoder.decode(&packet.data)?;
        let SourceFormat { layout, rate } = self.source;
        if buffer.sample_rate != rate {
            return Err(Error::Decode(format!(
                "the sample rate changes from {rate} to {} Hz",
                buffer.sample_rate
            )));
        }
        if buffer.layout == layout {
            return Ok(buffer.samples);
        }
        let mut samples = Vec::new();
        Mixer::new(buffer.layout, layout).process(&buffer.samples, &mut samples)?;
        Ok(samples)
    }

    fn silence(&mut self, mut length: u64, sink: &mut Sink) -> Result<(), Failure> {
        let channels = self.source.layout.channels();
        let zeros = vec![0.0; length.min(SILENCE_BLOCK) as usize * channels];
        while length > 0 {
            let part = length.min(SILENCE_BLOCK);
            self.sound(&zeros[..part as usize * channels], sink)?;
            length -= part;
        }
        Ok(())
    }

    /// Take the source's next samples as far as they are heard.
    fn sound(&mut self, samples: &[f32], sink: &mut Sink) -> Result<(), Failure> {
        let clock = self.clock.as_mut().expect("set by the first packet");
        let channels = self.source.layout.channels();
        let first = clock.count();
        clock.advance((samples.len() / channels) as u64);
        let from = self.heard.start.clamp(first, clock.count());
        let to = self.heard.end.clamp(from, clock.count());
        if from == to {
            return Ok(());
        }
        self.start.get_or_insert(clock.time(from));
        let within = |number: u64| (number - first) as usize * channels;
        self.chain.process(&samples[within(from)..within(to)], &mut self.ready)?;
        let mut packets = Vec::new();
        self.encoder.encode(&self.ready, &mut packets)?;
        self.ready.clear();
        self.send(packets, sink)
    }

    /// The last packet was given: convert what is left, and return the final
    /// setup data.
    pub fn finish(&mut self, sink: &mut Sink) -> Result<Vec<u8>, Failure> {
        self.chain.flush(&mut self.ready)?;
        let mut packets = Vec::new();
        self.encoder.encode(&self.ready, &mut packets)?;
        self.ready.clear();
        self.encoder.finish(&mut packets)?;
        let last = packets.pop();
        self.send(packets, sink)?;
        if let Some(last) = last {
            let packet = self.packet(last);
            sink(packet, Some(self.encoder.trim().end))?;
        }
        Ok(self.encoder.setup_data())
    }

    fn send(&mut self, packets: Vec<Encoded>, sink: &mut Sink) -> Result<(), Failure> {
        for encoded in packets {
            sink(self.packet(encoded), None)?;
        }
        Ok(())
    }

    fn packet(&mut self, encoded: Encoded) -> Packet {
        let start = self.start.unwrap_or_default().saturating_sub(self.delay_time());
        let pts = start + frames_to_time(self.written, self.output_rate);
        self.written += encoded.samples;
        Packet {
            track: self.track.id,
            pts,
            keyframe: true,
            data: encoded.data.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{parse, Command};

    const STEREO: SourceFormat = SourceFormat {
        layout: ChannelLayout::Stereo,
        rate: 48_000,
    };
    const MONO: SourceFormat = SourceFormat {
        layout: ChannelLayout::Mono,
        rate: 48_000,
    };

    #[test]
    fn the_rate_is_changed_with_as_few_channels_as_possible() {
        let at = |format, rate| SourceFormat { rate, ..format };
        for (from, to, before, resampled, after) in [
            (STEREO, STEREO, false, false, false),
            (STEREO, MONO, true, false, false),
            (MONO, STEREO, false, false, true),
            (STEREO, at(MONO, 8_000), true, true, false),
            (MONO, at(STEREO, 8_000), false, true, true),
            (STEREO, at(STEREO, 8_000), false, true, false),
        ] {
            let mut chain = Chain::new(from, to).unwrap();
            let steps = (chain.before.is_some(), chain.resampler.is_some(), chain.after.is_some());
            assert_eq!(steps, (before, resampled, after), "{from:?} to {to:?}");

            let samples = vec![0.25; 4_800 * from.layout.channels()];
            let mut output = Vec::new();
            chain.process(&samples, &mut output).unwrap();
            chain.flush(&mut output).unwrap();
            let expected = 4_800 * to.rate / from.rate;
            assert_eq!(output.len(), expected as usize * to.layout.channels());
        }
    }

    /// Everything `encoder` makes from `samples`, given `step` at a time.
    fn flac(encoder: &mut FlacPackets, samples: &[f32], step: usize) -> Vec<Encoded> {
        let mut packets = Vec::new();
        for part in samples.chunks(step) {
            encoder.encode(part, &mut packets).unwrap();
        }
        encoder.finish(&mut packets).unwrap();
        packets
    }

    #[test]
    fn flac_frames_do_not_depend_on_how_the_samples_come() {
        let samples: Vec<f32> = (0..20_002).map(|n| (n as f32 * 0.01).sin() * 0.5).collect();
        let make = |step| {
            let mut encoder = FlacPackets::new(ChannelLayout::Stereo, 48_000, 24).unwrap();
            let packets = flac(&mut encoder, &samples, step);
            (packets, encoder.setup_data())
        };
        let (packets, setup) = make(samples.len());
        let sizes: Vec<u64> = packets.iter().map(|packet| packet.samples).collect();
        assert_eq!(sizes, [4096, 4096, 1809]);
        for step in [2, 1_000, 8_192, 8_194] {
            let (others, other_setup) = make(step);
            assert_eq!(setup, other_setup);
            assert!(packets.iter().zip(&others).all(|(a, b)| a.data == b.data));
            assert_eq!(packets.len(), others.len());
        }

        // The reader checks every CRC, the total and the MD5.
        let mut file = setup;
        file.extend(packets.iter().flat_map(|packet| &packet.data));
        let mut reader = FlacReader::new(&file).unwrap();
        let mut count = 0;
        while let Some(block) = reader.next_block().unwrap() {
            count += block.samples.len();
        }
        assert_eq!(count, samples.len());
    }

    #[test]
    fn flac_takes_no_more_bits_than_the_source_has() {
        let bits = |size, source_bits| {
            match SoundEncoder::new(Codec::Flac, ChannelLayout::Mono, 8_000, size, source_bits) {
                Ok(SoundEncoder::Flac(encoder)) => encoder.info.bits_per_sample,
                _ => panic!("no FLAC encoder"),
            }
        };
        assert_eq!(bits(None, Some(8)), 16);
        assert_eq!(bits(None, Some(16)), 16);
        assert_eq!(bits(None, Some(20)), 24);
        assert_eq!(bits(None, Some(32)), 24);
        // Sound from a lossy codec has no size.
        assert_eq!(bits(None, None), 24);
        assert_eq!(bits(Some(SampleSize::S16), None), 16);
        assert_eq!(bits(Some(SampleSize::S32), Some(16)), 24);
    }

    /// A stage from 16-bit mono at 1 kHz to the same, whose packets are heard
    /// from 100 ms to 1 s.
    fn stage() -> SoundStage {
        let track = Track {
            id: TrackId(3),
            codec: Codec::Pcm(SampleFormat::S16),
            kind: TrackKind::Audio {
                sample_rate: 1_000,
                channels: 1,
            },
            extra_data: Vec::new(),
        };
        let audible = Audible {
            from: Duration::from_millis(100),
            to: Some(Duration::from_secs(1)),
        };
        let source = SourceFormat {
            layout: ChannelLayout::Mono,
            rate: 1_000,
        };
        let codec = Codec::Pcm(SampleFormat::S16);
        let line = ["-i", "in.wav", "out.wav"].map(String::from);
        let Ok(Command::Transcode(args)) = parse(&line) else {
            panic!("not a conversion");
        };
        SoundStage::new(&track, source, audible, codec, &args).unwrap()
    }

    /// Push packets of `length` samples at `times`, in ms, whose samples are
    /// their packet's number from 1, and return the time and samples that come
    /// out.
    fn push(
        times: &[u64],
        length: usize,
        broken: Option<usize>,
    ) -> (Duration, Vec<i16>, Damage) {
        let mut stage = stage();
        let mut damage = Damage::default();
        let mut out: Vec<Packet> = Vec::new();
        let mut sink = |packet, _| {
            out.push(packet);
            Ok(())
        };
        for (n, &time) in times.iter().enumerate() {
            let bytes = 2 * length - usize::from(broken == Some(n));
            let packet = Packet {
                track: TrackId(3),
                pts: Duration::from_millis(time),
                keyframe: true,
                data: [n as u8 + 1, 0].repeat(length)[..bytes].to_vec().into(),
            };
            assert!(stage.push(&packet, &mut damage, &mut sink).is_ok());
        }
        assert!(stage.finish(&mut sink).is_ok());
        let samples = out.iter().flat_map(|packet| packet.data.as_chunks::<2>().0);
        (out[0].pts, samples.map(|bytes| i16::from_le_bytes(*bytes)).collect(), damage)
    }

    fn runs(samples: &[i16]) -> Vec<(i16, usize)> {
        samples.chunk_by(|a, b| a == b).map(|run| (run[0], run.len())).collect()
    }

    #[test]
    fn a_stage_cuts_fills_and_drops() {
        // Heard are 100 ms to 1 s.
        let (start, samples, _) = push(&[0, 200, 400, 600, 800, 1000], 200, None);
        assert_eq!(start, Duration::from_millis(100));
        assert_eq!(runs(&samples), [(1, 100), (2, 200), (3, 200), (4, 200), (5, 200)]);

        // A little early and late is still one behind the other.
        let (_, samples, _) = push(&[0, 210, 380, 620, 799], 200, None);
        assert_eq!(runs(&samples), [(1, 100), (2, 200), (3, 200), (4, 200), (5, 200)]);

        // 50 ms are missing, and then 30 ms are there twice.
        let (_, samples, _) = push(&[0, 250, 420, 620], 200, None);
        assert_eq!(runs(&samples), [(1, 100), (0, 50), (2, 200), (3, 170), (4, 200)]);

        // The first packet that is heard may come late.
        let (start, samples, _) = push(&[150, 350], 200, None);
        assert_eq!(start, Duration::from_millis(150));
        assert_eq!(runs(&samples), [(1, 200), (2, 200)]);
    }

    #[test]
    fn a_broken_packet_becomes_silence_of_its_length() {
        // It lacks half a sample, so it has one less.
        let (_, samples, damage) = push(&[0, 200, 400], 200, Some(1));
        assert_eq!(runs(&samples), [(1, 100), (0, 199), (3, 200)]);
        let warning = damage.warning().unwrap();
        assert!(warning.starts_with("1 packet of sound could not be decoded and was"), "{warning}");
        assert!(warning.contains("in track 3 at 0.200 s: "), "{warning}");
        assert!(Damage::default().warning().is_none());

        // The last one, behind which no packet shows that something is
        // missing.
        let (_, samples, _) = push(&[0, 200, 400], 200, Some(2));
        assert_eq!(runs(&samples), [(1, 100), (2, 200), (0, 199)]);
        // One so short that its loss would pass for jitter.
        let times: Vec<u64> = (0..14).map(|n| n * 10).collect();
        let (_, samples, _) = push(&times, 10, Some(11));
        assert_eq!(runs(&samples), [(11, 10), (0, 9), (13, 10), (14, 10)]);
    }
}
