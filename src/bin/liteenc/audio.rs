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
    SampleClock, Speaker, Step, MAX_RATE, MIN_RATE,
};
use lite_encoder::codec::aac::encoder::{AacEncoder, AacRate, AacSettings};
use lite_encoder::codec::aac::AacDecoder;
use lite_encoder::codec::ac3::encoder::{self as ac3, Ac3Encoder, Ac3Settings};
use lite_encoder::codec::ac3::Ac3Decoder;
use lite_encoder::codec::dts::DtsDecoder;
use lite_encoder::codec::alac::{self, AlacDecoder, AlacEncoder};
use lite_encoder::codec::flac::decoder::update_md5;
use lite_encoder::codec::flac::encoder::BLOCK_SIZE;
use lite_encoder::codec::flac::md5::Md5;
use lite_encoder::codec::flac::{metadata, FlacReader, FrameEncoder, StreamInfo};
use lite_encoder::codec::g711::Law;
use lite_encoder::codec::mp2_encode::{self as mp2, Mp2Encoder, Mp2Settings};
use lite_encoder::codec::mp3::encoder::{self as mp3, Mp3Encoder, Mp3Rate, Mp3Settings};
use lite_encoder::codec::mp3::{FrameHeader, Mp3Decoder};
use lite_encoder::codec::opus::encoder::{
    OpusComplexity, OpusEncoder, OpusFrame, OpusMode, OpusPacket, OpusSettings,
};
use lite_encoder::codec::opus::OpusDecoder;
use lite_encoder::codec::vorbis::encoder::{
    self as vorbis_encoder, VorbisEncoder, VorbisPacket, VorbisRate, VorbisSettings,
};
use lite_encoder::codec::vorbis::{self, VorbisDecoder};
use lite_encoder::demux::ogg::is_setup;
use lite_encoder::demux::{flac, Audible, Demuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::Trim;
use lite_encoder::probe::Container;
use lite_encoder::{registry, Error};

use crate::args::{CodecSpec, SampleSize, TranscodeArgs};
use crate::filters::stage::SoundLink;
use crate::graph;
use crate::run::{check_writable, Failure};

/// Samples per channel made at a time where silence fills a gap.
const SILENCE_BLOCK: u64 = 4096;

// ---------------------------------------------------------------- choosing --

/// Refuse what the file can't hold, before there is a file.
fn check_sound(args: &TranscodeArgs, container: Container, codec: Codec) -> Result<(), Failure> {
    if container == Container::Mp4 && !args.is_quicktime && codec == Codec::Pcm(SampleFormat::U8) {
        return Err(Failure::unsupported(
            "an MP4 file has no samples of 8 bits; a .mov file does, and pcm_s16le has 16",
        ));
    }
    check_writable(container, codec)
}

/// The codec that sound from `track` gets in `container`: `None` to copy it.
pub fn target_codec(
    args: &TranscodeArgs,
    container: Container,
    track: &Track,
) -> Result<Option<Codec>, Failure> {
    let container = args.packet_container(container);
    let is_mp2_file = args.output.extension().is_some_and(|name| name.eq_ignore_ascii_case("mp2"));
    // What sound becomes when nothing is named but it can't stay as it is.
    let usual = match container {
        Container::Wav | Container::Aiff | Container::Null | Container::Checksum(_) => {
            Some(Codec::Pcm(SampleFormat::S16))
        }
        Container::Flac => Some(Codec::Flac),
        Container::Mp3 if is_mp2_file => Some(Codec::Mp2),
        Container::Mp3 | Container::Avi => Some(Codec::Mp3),
        Container::MpegPs => Some(Codec::Mp2),
        Container::Ac3 => Some(Codec::Ac3),
        Container::Pcm(format) => Some(Codec::Pcm(format)),
        Container::G711(law) => Some(law.codec()),
        Container::Mp4 | Container::MpegTs | Container::Flv | Container::Adts => {
            Some(Codec::Aac)
        },
        Container::WebM | Container::Ogg => Some(Codec::Opus),
        _ => None,
    };
    // Other sound in a file of this name would confuse players.
    let is_opus_file = container == Container::Ogg
        && args.output.extension().is_some_and(|name| name.eq_ignore_ascii_case("opus"));
    // Not every player looks for these in such a file, so they stay only if asked
    // to.
    let is_odd = match container {
        Container::Mp4 => {
            matches!(track.codec, Codec::Mp3 | Codec::Mp2) || track.codec.sample_bytes().is_some()
        }
        Container::Avi => matches!(track.codec, Codec::Aac | Codec::Flac | Codec::Eac3),
        Container::Wav | Container::Aiff => matches!(track.codec, Codec::Pcma | Codec::Pcmu),
        Container::Mp3 => is_mp2_file && track.codec == Codec::Mp3,
        _ => false,
    };
    let stays =
        registry::can_write(container, track.codec) && !is_odd && !container.is_for_tests();
    let change = args.sound_change().or(graph::maker(track.id));
    let codec = match (args.audio, change) {
        (None, None) if is_opus_file && track.codec != Codec::Opus => Codec::Opus,
        (Some(CodecSpec::To(codec)), _) => codec,
        (None, Some(flag)) => match usual {
            Some(codec) => codec,
            None if registry::can_write(container, Codec::Aac) => Codec::Aac,
            None => {
                return Err(Failure::unsupported(format!(
                    "`{flag}` changes the sound, and this build has no encoder for the sound \
                     that a {container} file holds"
                )));
            }
        },
        (None, None) if !stays && usual.is_some() => {
            usual.expect("just checked")
        }
        (None | Some(CodecSpec::Copy), _) => {
            if container == Container::WebM && track.codec == Codec::Aac {
                return Err(Failure::unsupported(
                    "WebM cannot hold aac audio; add -c:a opus to convert it, write to a .mkv \
                     file to keep it, or add -an to leave it out",
                ));
            }
            check_sound(args, container, track.codec)?;
            if is_opus_file && track.codec != Codec::Opus {
                return Err(only_opus());
            }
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
    check_sound(args, container, codec)?;
    if is_opus_file && codec != Codec::Opus {
        return Err(only_opus());
    }
    if args.sample_size.is_some() && !matches!(codec, Codec::Flac | Codec::Alac) {
        return Err(Failure::usage("`-sample_fmt` is for FLAC and ALAC: add -c:a flac or -c:a alac"));
    }
    if args.dialogue_level.is_some() && codec != Codec::Ac3 {
        return Err(Failure::usage("`-dialnorm` is for AC-3: add -c:a ac3"));
    }
    if let Some(flag) = args.sound_rate() {
        let (takes_it, what) = match args.audio_quality {
            Some(_) => {
                (matches!(codec, Codec::Aac | Codec::Mp3 | Codec::Vorbis), "AAC, MP3 and Vorbis")
            }
            None => (
                matches!(
                    codec,
                    Codec::Aac | Codec::Mp3 | Codec::Mp2 | Codec::Opus | Codec::Vorbis | Codec::Ac3
                ),
                "AAC, MP3, MP2, Opus, Vorbis and AC-3",
            ),
        };
        if !takes_it {
            return Err(Failure::usage(format!(
                "`{flag}` is for {what}, and a {container} file gets {} here",
                codec.name()
            )));
        }
    }
    if let Some(rate) = args.sample_rate.filter(|rate| !(MIN_RATE..=MAX_RATE).contains(rate)) {
        return Err(Failure::unsupported(format!(
            "`-ar` takes {MIN_RATE} to {MAX_RATE} Hz, not {rate}"
        )));
    }
    if let Some(channels) = args.channels {
        layout_for(channels)?;
    }
    match codec {
        Codec::Aac => AacPackets::check(args)?,
        Codec::Mp3 => Mp3Packets::check(args)?,
        Codec::Mp2 => Mp2Packets::check(args)?,
        Codec::Opus => OpusPackets::check(args)?,
        Codec::Ac3 => Ac3Packets::check(args)?,
        Codec::Vorbis => VorbisPackets::check(args)?,
        _ => {}
    }
    Ok(Some(codec))
}

fn only_opus() -> Failure {
    Failure::usage("a .opus file holds Opus; name the output .ogg or .oga for other sound")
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
    Opus {
        decoder: Box<OpusDecoder>,
        /// Samples still to leave out, at the start of a later part of an Ogg
        /// file. For the first one the demuxer says where the sound starts.
        skip: usize,
    },
    Vorbis(Box<VorbisDecoder>),
    Ac3(Box<Ac3Decoder>),
    Dts(Box<DtsDecoder>),
    Flac {
        /// What a FLAC file with a single frame has in front of it.
        head: Vec<u8>,
        bits: u8,
        layout: Option<ChannelLayout>,
    },
    Alac(Box<AlacDecoder>),
    Pcm {
        format: SampleFormat,
        layout: ChannelLayout,
        rate: u32,
    },
    G711 {
        law: Law,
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
        Codec::Ac3,
        Codec::Eac3,
        Codec::DTS,
        Codec::Opus,
        Codec::Vorbis,
        Codec::Flac,
        Codec::Alac,
        Codec::Pcma,
        Codec::Pcmu,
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
            Codec::Ac3 | Codec::Eac3 => SoundDecoder::Ac3(Box::default()),
            Codec::DTS => SoundDecoder::Dts(Box::default()),
            Codec::Opus => SoundDecoder::Opus {
                decoder: Box::new(OpusDecoder::new(setup).map_err(Failure::from_input)?),
                skip: 0,
            },
            Codec::Vorbis => SoundDecoder::Vorbis(Box::new(
                VorbisDecoder::new(setup).map_err(Failure::from_input)?,
            )),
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
            Codec::Alac => {
                SoundDecoder::Alac(Box::new(AlacDecoder::new(setup).map_err(Failure::from_input)?))
            }
            Codec::Pcm(_) | Codec::Pcma | Codec::Pcmu => {
                let layout = match setup.first_chunk() {
                    Some(&mask) => ChannelLayout::from_mask(u32::from_le_bytes(mask))
                        .filter(|layout| layout.channels() == usize::from(channels)),
                    None => None,
                }
                .map_or_else(|| layout_for(channels), Ok)?;
                let rate = sample_rate;
                match track.codec {
                    Codec::Pcm(format) => SoundDecoder::Pcm { format, layout, rate },
                    Codec::Pcma => SoundDecoder::G711 { law: Law::A, layout, rate },
                    _ => SoundDecoder::G711 { law: Law::Mu, layout, rate },
                }
            }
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
            SoundDecoder::Ac3(decoder) => (&decoder.decode(packet)?).try_into(),
            SoundDecoder::Dts(decoder) => (&decoder.decode(packet)?).try_into(),
            SoundDecoder::Opus { decoder, skip } => {
                if is_setup(Codec::Opus, packet) {
                    **decoder = OpusDecoder::new(packet)?;
                    *skip = decoder.pre_skip().into();
                    return from_planes(&vec![Vec::new(); decoder.channels().into()], OPUS_RATE);
                }
                let mut sound = decoder.decode(packet)?;
                let skipped = sound.samples().min(*skip);
                *skip -= skipped;
                for channel in &mut sound.channels {
                    channel.drain(..skipped);
                }
                from_planes(&sound.channels, OPUS_RATE)
            }
            SoundDecoder::Vorbis(decoder) => {
                let planes = decoder.decode(packet)?;
                from_planes(&planes, decoder.info().sample_rate)
            }
            SoundDecoder::Flac { head, layout, .. } => {
                if is_setup(Codec::Flac, packet) {
                    let info = metadata::read(packet)?.stream_info;
                    let info = StreamInfo { total_samples: 0, md5: [0; 16], ..info };
                    *head = flac::setup_data(&info, None);
                    let channels = vec![Vec::new(); info.channels.into()];
                    return from_planes(&channels, info.sample_rate);
                }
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
            SoundDecoder::Alac(decoder) => {
                let block = decoder.decode(packet)?;
                let mut buffer = AudioBuffer::try_from(&block)?;
                let mask = alac::speaker_mask(decoder.setup().channels);
                buffer.layout = ChannelLayout::from_mask(mask).unwrap_or(buffer.layout);
                Ok(buffer)
            }
            SoundDecoder::Pcm {
                format,
                layout,
                rate,
            } => {
                let mut buffer = AudioBuffer::empty(*layout, *rate);
                format::read(packet, *format, ByteOrder::Little, &mut buffer.samples)?;
                whole(buffer)
            }
            SoundDecoder::G711 { law, layout, rate } => {
                let mut buffer = AudioBuffer::empty(*layout, *rate);
                let sample = |&byte| f32::from(law.expand(byte)) / 32768.0;
                buffer.samples.extend(packet.iter().map(sample));
                whole(buffer)
            }
        }
    }

    /// Packets are missing in front of the next one.
    fn note_gap(&mut self) {
        match self {
            SoundDecoder::Mpeg(decoder) => decoder.note_gap(),
            SoundDecoder::Vorbis(decoder) => decoder.note_gap(),
            SoundDecoder::Dts(decoder) => decoder.reset(),
            _ => {}
        }
    }

    /// Bits in a sample of the source, when they are whole numbers.
    fn bits(&self) -> Option<u8> {
        match self {
            SoundDecoder::Flac { bits, .. } => Some(*bits),
            SoundDecoder::Alac(decoder) => Some(decoder.setup().bits),
            SoundDecoder::Pcm { format, .. } if !format.is_float() => {
                Some(format.bytes() as u8 * 8)
            }
            SoundDecoder::G711 { .. } => Some(16),
            _ => None,
        }
    }
}

/// Refuse sound with a sample for only some of its channels at the end.
fn whole(buffer: AudioBuffer) -> Result<AudioBuffer, Error> {
    if !buffer.samples.len().is_multiple_of(buffer.layout.channels()) {
        return Err(Error::Decode("a packet ends between two channels".into()));
    }
    Ok(buffer)
}

/// Every Opus decoder's output rate.
const OPUS_RATE: u32 = 48_000;

/// What a track decodes to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceFormat {
    layout: ChannelLayout,
    rate: u32,
}

impl SourceFormat {
    /// What the first packets of a track decode to.
    pub fn of(track: &Track, demuxer: &mut dyn Demuxer) -> Result<Self, Failure> {
        let mut sample = Sample::new(track)?;
        while sample.format.is_none() {
            match demuxer.read_packet_if(&mut |info| info.track == track.id)? {
                Some(packet) if packet.track == track.id => sample.add(&packet),
                Some(_) => {}
                None => break,
            }
        }
        sample.finish(track)
    }

    /// The same between two filters.
    pub fn link(self) -> SoundLink {
        SoundLink { layout: self.layout, rate: self.rate }
    }
}

impl From<SoundLink> for SourceFormat {
    fn from(link: SoundLink) -> Self {
        SourceFormat { layout: link.layout, rate: link.rate }
    }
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
    Aac(Box<AacPackets>),
    Mp3(Box<Mp3Packets>),
    Mp2(Box<Mp2Packets>),
    Flac(Box<FlacPackets>),
    Alac(Box<AlacPackets>),
    Opus(Box<OpusPackets>),
    Ac3(Box<Ac3Packets>),
    Vorbis(Box<VorbisPackets>),
    Pcm {
        codec: Codec,
        layout: ChannelLayout,
        writer: SampleWriter,
    },
}

impl SoundEncoder {
    /// The codecs [`SoundEncoder::new`] takes.
    pub const CODECS: &'static [Codec] = &[
        Codec::Aac,
        Codec::Mp3,
        Codec::Mp2,
        Codec::Opus,
        Codec::Vorbis,
        Codec::Ac3,
        Codec::Flac,
        Codec::Alac,
        Codec::Pcma,
        Codec::Pcmu,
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
        args: &TranscodeArgs,
        source_bits: Option<u8>,
    ) -> Result<Self, Failure> {
        Ok(match codec {
            Codec::Aac => SoundEncoder::Aac(Box::new(AacPackets::new(layout, rate, args)?)),
            Codec::Mp3 => SoundEncoder::Mp3(Box::new(Mp3Packets::new(layout, rate, args)?)),
            Codec::Mp2 => SoundEncoder::Mp2(Box::new(Mp2Packets::new(layout, rate, args)?)),
            Codec::Opus => SoundEncoder::Opus(Box::new(OpusPackets::new(layout, args)?)),
            Codec::Ac3 => SoundEncoder::Ac3(Box::new(Ac3Packets::new(layout, rate, args)?)),
            Codec::Vorbis => {
                SoundEncoder::Vorbis(Box::new(VorbisPackets::new(layout, rate, args)?))
            }
            Codec::Pcm(_) | Codec::Pcma | Codec::Pcmu => {
                // G.711 is made out of 16-bit samples.
                let format = if let Codec::Pcm(format) = codec { format } else { SampleFormat::S16 };
                let writer = SampleWriter::new(format, ByteOrder::Little, Dither::None);
                SoundEncoder::Pcm { codec, layout, writer }
            }
            Codec::Flac | Codec::Alac => {
                let bits = match (args.sample_size, source_bits) {
                    (Some(SampleSize::S16), _) | (None, Some(..=16)) => 16,
                    (Some(SampleSize::S32), _) | (None, _) => 24,
                };
                if codec == Codec::Alac {
                    SoundEncoder::Alac(Box::new(AlacPackets::new(layout, rate, bits)?))
                } else {
                    SoundEncoder::Flac(Box::new(FlacPackets::new(layout, rate, bits)?))
                }
            }
            other => unreachable!("target_codec refuses {}", other.name()),
        })
    }

    /// The setup data for the output track, as far as it is known now. Final
    /// after [`Self::finish`].
    fn setup_data(&self) -> Vec<u8> {
        match self {
            SoundEncoder::Aac(encoder) => encoder.encoder.audio_specific_config(),
            // Every frame says all that a decoder needs.
            SoundEncoder::Mp3(_) | SoundEncoder::Mp2(_) | SoundEncoder::Ac3(_) => Vec::new(),
            SoundEncoder::Flac(encoder) => encoder.setup_data(),
            SoundEncoder::Alac(encoder) => encoder.encoder.setup().to_bytes().to_vec(),
            SoundEncoder::Opus(encoder) => encoder.encoder.head().to_bytes(),
            SoundEncoder::Vorbis(encoder) => vorbis::join_headers(encoder.encoder.headers()),
            SoundEncoder::Pcm { layout, .. } => layout.mask().to_le_bytes().to_vec(),
        }
    }

    /// What a player has to leave out at both ends of the packets. The start
    /// is known from the beginning, the end after [`Self::finish`]. Lossless
    /// codecs have no such samples.
    fn trim(&self) -> Trim {
        match self {
            SoundEncoder::Aac(encoder) => encoder.trim(),
            SoundEncoder::Mp3(encoder) => encoder.trim(),
            SoundEncoder::Mp2(encoder) => encoder.trim(),
            SoundEncoder::Opus(encoder) => encoder.trim(),
            SoundEncoder::Ac3(encoder) => encoder.trim(),
            SoundEncoder::Vorbis(encoder) => encoder.trim(),
            SoundEncoder::Flac(_) | SoundEncoder::Alac(_) | SoundEncoder::Pcm { .. } => {
                Trim::default()
            }
        }
    }

    /// Take in interleaved samples, and append the packets they complete.
    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        match self {
            SoundEncoder::Aac(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Mp3(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Mp2(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Flac(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Alac(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Opus(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Ac3(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Vorbis(encoder) => encoder.encode(samples, packets),
            SoundEncoder::Pcm { codec, layout, writer } => {
                if !samples.is_empty() {
                    let mut data = Vec::new();
                    writer.write(samples, &mut data);
                    if let Some(law) = Law::of(*codec) {
                        let (samples, _) = data.as_chunks::<2>();
                        data = samples.iter().map(|&s| law.compress(i16::from_le_bytes(s))).collect();
                    }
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
            SoundEncoder::Aac(encoder) => encoder.finish(packets),
            SoundEncoder::Mp3(encoder) => encoder.finish(packets),
            SoundEncoder::Mp2(encoder) => encoder.finish(packets),
            SoundEncoder::Flac(encoder) => encoder.finish(packets),
            SoundEncoder::Alac(encoder) => encoder.finish(packets),
            SoundEncoder::Opus(encoder) => encoder.finish(packets),
            SoundEncoder::Ac3(encoder) => encoder.finish(packets),
            SoundEncoder::Vorbis(encoder) => encoder.finish(packets),
            SoundEncoder::Pcm { .. } => Ok(()),
        }
    }

    fn codec(&self) -> Codec {
        match self {
            SoundEncoder::Aac(_) => Codec::Aac,
            SoundEncoder::Mp3(_) => Codec::Mp3,
            SoundEncoder::Mp2(_) => Codec::Mp2,
            SoundEncoder::Flac(_) => Codec::Flac,
            SoundEncoder::Alac(_) => Codec::Alac,
            SoundEncoder::Opus(_) => Codec::Opus,
            SoundEncoder::Ac3(_) => Codec::Ac3,
            SoundEncoder::Vorbis(_) => Codec::Vorbis,
            SoundEncoder::Pcm { codec, .. } => *codec,
        }
    }

    fn layout(&self) -> ChannelLayout {
        match self {
            SoundEncoder::Aac(encoder) => encoder.layout,
            SoundEncoder::Mp3(encoder) => encoder.layout,
            SoundEncoder::Mp2(encoder) => encoder.layout,
            SoundEncoder::Flac(encoder) => encoder.layout,
            SoundEncoder::Alac(encoder) => encoder.layout,
            SoundEncoder::Opus(encoder) => encoder.layout,
            SoundEncoder::Ac3(encoder) => encoder.layout,
            SoundEncoder::Vorbis(encoder) => encoder.layout,
            SoundEncoder::Pcm { layout, .. } => *layout,
        }
    }
}

/// Makes AAC packets, and counts what a player has to leave out.
pub struct AacPackets {
    layout: ChannelLayout,
    encoder: AacEncoder,
    /// Samples per channel taken in, and in the packets.
    given: u64,
    made: u64,
}

impl AacPackets {
    /// Samples per channel in a packet.
    const BLOCK: u64 = 1024;
    /// The sample rates AAC has.
    const RATES: [u32; 13] = [
        7_350, 8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000,
        88_200, 96_000,
    ];

    /// Refuse a sample rate or channel count that was asked for and that AAC
    /// doesn't have.
    fn check(args: &TranscodeArgs) -> Result<(), Failure> {
        if let Some(quality) = args.audio_quality.filter(|q| !(0.0..=1.0).contains(q)) {
            return Err(Failure::usage(format!(
                "`-q:a` goes from 0 (smallest) to 1 (best) for AAC, not {quality}"
            )));
        }
        if let Some(rate) = args.sample_rate.filter(|rate| !Self::RATES.contains(rate)) {
            return Err(Failure::unsupported(format!(
                "AAC has no sample rate of {rate} Hz; the nearest above is {} Hz",
                Self::rate_for(rate)
            )));
        }
        if args.channels == Some(7) {
            return Err(Failure::unsupported("AAC has no layout of 7 channels; use -ac 6 or 8"));
        }
        Ok(())
    }

    /// The sample rate for sound of `rate` Hz: the same if AAC has it, else
    /// the next one above, which keeps all of the sound.
    fn rate_for(rate: u32) -> u32 {
        Self::RATES.into_iter().find(|&r| r >= rate).unwrap_or(96_000)
    }

    /// The speakers for sound of `layout`: the same if AAC has them, else the
    /// smallest set that keeps all channels apart. With `exact`, as many
    /// channels as `layout` has.
    fn layout_for(layout: ChannelLayout, exact: bool) -> ChannelLayout {
        match layout {
            ChannelLayout::Quad if exact => ChannelLayout::Surround40,
            ChannelLayout::Stereo21 if exact => ChannelLayout::Surround30,
            ChannelLayout::Quad => ChannelLayout::Surround50,
            ChannelLayout::Stereo21 | ChannelLayout::Surround51Side => ChannelLayout::Surround51,
            ChannelLayout::Surround61 | ChannelLayout::Surround71Wide => ChannelLayout::Surround71,
            same => same,
        }
    }

    /// Bits per second when none are asked for: 64 kb/s for every channel but
    /// the low-frequency one, and less for sound of few samples per second.
    fn usual_rate(layout: ChannelLayout, rate: u32) -> u32 {
        full_channels(layout) * (rate + rate / 2).min(64_000)
    }

    fn new(layout: ChannelLayout, rate: u32, args: &TranscodeArgs) -> Result<Self, Failure> {
        let settings = AacSettings {
            sample_rate: rate,
            channels: layout.channels() as u16,
            rate: match (args.audio_bitrate, args.audio_quality) {
                (_, Some(quality)) => AacRate::Quality(quality),
                (Some(bits), _) => AacRate::Constant(bits),
                _ => AacRate::Constant(Self::usual_rate(layout, rate)),
            },
            bandwidth: None,
        };
        let encoder = AacEncoder::new(settings).map_err(|error| match error {
            Error::Spec(reason) | Error::Encode(reason) => Failure::unsupported(reason),
            other => other.into(),
        })?;
        Ok(AacPackets {
            layout,
            encoder,
            given: 0,
            made: 0,
        })
    }

    fn trim(&self) -> Trim {
        let start = self.encoder.delay();
        let end = self.made.saturating_sub(u64::from(start) + self.given);
        Trim {
            start,
            end: end as u32,
        }
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        self.given += (samples.len() / self.layout.channels()) as u64;
        let blocks = self.encoder.encode(samples)?;
        self.add(blocks, packets);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        let blocks = self.encoder.finish()?;
        self.add(blocks, packets);
        Ok(())
    }

    fn add(&mut self, blocks: Vec<Vec<u8>>, packets: &mut Vec<Encoded>) {
        self.made += blocks.len() as u64 * Self::BLOCK;
        packets.extend(blocks.into_iter().map(|data| Encoded {
            data,
            samples: Self::BLOCK,
        }));
    }
}

/// Makes MP3 packets, and counts what a player has to leave out.
pub struct Mp3Packets {
    layout: ChannelLayout,
    encoder: Mp3Encoder,
    /// Samples per channel taken in, and in the packets.
    given: u64,
    made: u64,
}

impl Mp3Packets {
    /// Refuse a sample rate or channel count that was asked for and that MP3
    /// doesn't have.
    fn check(args: &TranscodeArgs) -> Result<(), Failure> {
        if let Some(quality) = args.audio_quality.filter(|q| !(0.0..=9.0).contains(q)) {
            return Err(Failure::usage(format!(
                "`-q:a` goes from 0 (best) to 9 (smallest) for MP3, not {quality}"
            )));
        }
        if let Some(rate) = args.sample_rate.filter(|rate| !mp3::SAMPLE_RATES.contains(rate)) {
            return Err(Failure::unsupported(format!(
                "MP3 has no sample rate of {rate} Hz; the nearest is {} Hz",
                Self::rate_for(rate)
            )));
        }
        if let Some(channels) = args.channels.filter(|&channels| channels > 2) {
            return Err(Failure::unsupported(format!(
                "MP3 has 1 or 2 channels, not {channels}; use -ac 2"
            )));
        }
        Ok(())
    }

    /// The sample rate for sound of `rate` Hz: the nearest that MP3 has.
    fn rate_for(rate: u32) -> u32 {
        let nearest = mp3::SAMPLE_RATES.into_iter().min_by_key(|has| has.abs_diff(rate));
        nearest.expect("a list with rates in it")
    }

    /// The speakers for sound of `layout`: more than one are mixed to two.
    fn layout_for(layout: ChannelLayout) -> ChannelLayout {
        match layout {
            ChannelLayout::Mono => ChannelLayout::Mono,
            _ => ChannelLayout::Stereo,
        }
    }

    /// Bits per second when none are asked for: 64 kb/s for each channel, and
    /// less for sound of few samples per second. MP3 has all of these.
    fn usual_rate(layout: ChannelLayout, rate: u32) -> u32 {
        let channel = match rate {
            ..=12_000 => 16_000,
            12_001..=24_000 => 32_000,
            _ => 64_000,
        };
        channel * layout.channels() as u32
    }

    fn new(layout: ChannelLayout, rate: u32, args: &TranscodeArgs) -> Result<Self, Failure> {
        let settings = Mp3Settings {
            sample_rate: rate,
            channels: layout.channels() as u16,
            rate: match (args.audio_bitrate, args.audio_quality) {
                (_, Some(quality)) => Mp3Rate::Quality(quality),
                (Some(bits), _) => Mp3Rate::Constant(bits),
                _ => Mp3Rate::Constant(Self::usual_rate(layout, rate)),
            },
        };
        let encoder = Mp3Encoder::new(settings).map_err(|error| match error {
            Error::Spec(reason) | Error::Encode(reason) => Failure::unsupported(reason),
            other => other.into(),
        })?;
        Ok(Mp3Packets {
            layout,
            encoder,
            given: 0,
            made: 0,
        })
    }

    fn trim(&self) -> Trim {
        let start = self.encoder.delay();
        let end = self.made.saturating_sub(u64::from(start) + self.given);
        Trim {
            start,
            end: end as u32,
        }
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        self.given += (samples.len() / self.layout.channels()) as u64;
        let frames = self.encoder.encode(samples)?;
        self.add(frames, packets);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        let frames = self.encoder.finish()?;
        self.add(frames, packets);
        Ok(())
    }

    fn add(&mut self, frames: Vec<Vec<u8>>, packets: &mut Vec<Encoded>) {
        let samples = u64::from(self.encoder.frame_samples());
        self.made += frames.len() as u64 * samples;
        packets.extend(frames.into_iter().map(|data| Encoded { data, samples }));
    }
}

/// Makes MP2 packets, and counts what a player has to leave out.
pub struct Mp2Packets {
    layout: ChannelLayout,
    encoder: Mp2Encoder,
    /// Samples per channel taken in, and in the packets.
    given: u64,
    made: u64,
}

impl Mp2Packets {
    /// Refuse a sample rate or channel count that was asked for and that MP2
    /// doesn't have.
    fn check(args: &TranscodeArgs) -> Result<(), Failure> {
        if let Some(rate) = args.sample_rate.filter(|rate| !mp2::SAMPLE_RATES.contains(rate)) {
            return Err(Failure::unsupported(format!(
                "MP2 has no sample rate of {rate} Hz; the nearest is {} Hz",
                Self::rate_for(rate)
            )));
        }
        if let Some(channels) = args.channels.filter(|&channels| channels > 2) {
            return Err(Failure::unsupported(format!(
                "MP2 has 1 or 2 channels, not {channels}; use -ac 2"
            )));
        }
        Ok(())
    }

    /// The sample rate for sound of `rate` Hz: the nearest that MP2 has.
    fn rate_for(rate: u32) -> u32 {
        let nearest = mp2::SAMPLE_RATES.into_iter().min_by_key(|has| has.abs_diff(rate));
        nearest.expect("a list with rates in it")
    }

    fn new(layout: ChannelLayout, rate: u32, args: &TranscodeArgs) -> Result<Self, Failure> {
        // The same as from ffmpeg, but no more for one channel than for each of
        // two.
        let channels = layout.channels() as u16;
        let usual = if rate < 32_000 { 160_000 } else { 192_000 * u32::from(channels) };
        let bit_rate = args.audio_bitrate.unwrap_or(usual);
        let settings = Mp2Settings { sample_rate: rate, channels, bit_rate };
        let encoder = Mp2Encoder::new(settings).map_err(|error| match error {
            Error::Spec(reason) | Error::Encode(reason) => Failure::unsupported(reason),
            other => other.into(),
        })?;
        Ok(Mp2Packets { layout, encoder, given: 0, made: 0 })
    }

    fn trim(&self) -> Trim {
        let start = self.encoder.delay();
        let end = self.made.saturating_sub(u64::from(start) + self.given);
        Trim { start, end: end as u32 }
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        self.given += (samples.len() / self.layout.channels()) as u64;
        let frames = self.encoder.encode(samples)?;
        self.add(frames, packets);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        let frames = self.encoder.finish();
        self.add(frames, packets);
        Ok(())
    }

    fn add(&mut self, frames: Vec<Vec<u8>>, packets: &mut Vec<Encoded>) {
        let samples = u64::from(self.encoder.frame_samples());
        self.made += frames.len() as u64 * samples;
        packets.extend(frames.into_iter().map(|data| Encoded { data, samples }));
    }
}

/// The channels of `layout` without the low-frequency one, which needs hardly
/// any bits.
fn full_channels(layout: ChannelLayout) -> u32 {
    layout.speakers().iter().filter(|&&s| s != Speaker::LowFrequency).count() as u32
}

/// Makes AC-3 packets, and counts what a player has to leave out.
pub struct Ac3Packets {
    layout: ChannelLayout,
    encoder: Ac3Encoder,
    /// Samples per channel taken in, and in the packets.
    given: u64,
    made: u64,
}

impl Ac3Packets {
    /// Refuse a sample rate or channel count that was asked for and that AC-3
    /// doesn't have.
    fn check(args: &TranscodeArgs) -> Result<(), Failure> {
        if let Some(rate) = args.sample_rate.filter(|rate| !ac3::SAMPLE_RATES.contains(rate)) {
            return Err(Failure::unsupported(format!(
                "AC-3 has no sample rate of {rate} Hz; the nearest is {} Hz",
                Self::rate_for(rate)
            )));
        }
        if let Some(channels) = args.channels.filter(|&channels| channels > 6) {
            return Err(Failure::unsupported(format!(
                "AC-3 has 1 to 6 channels, not {channels}; use -ac 6"
            )));
        }
        Ok(())
    }

    /// The sample rate for sound of `rate` Hz: the nearest that AC-3 has.
    fn rate_for(rate: u32) -> u32 {
        let nearest = ac3::SAMPLE_RATES.into_iter().min_by_key(|has| has.abs_diff(rate));
        nearest.expect("a list with rates in it")
    }

    /// The speakers for sound of `layout`: more than AC-3 has are mixed to 5.1.
    fn layout_for(layout: ChannelLayout) -> ChannelLayout {
        match ac3::channel_mode(layout) {
            Some(_) => layout,
            None => ChannelLayout::Surround51,
        }
    }

    /// Bits per second when none are asked for, the same as from ffmpeg.
    fn usual_rate(layout: ChannelLayout) -> u32 {
        match full_channels(layout) {
            1 => 96_000,
            2 => 192_000,
            3 => 320_000,
            4 => 384_000,
            _ => 448_000,
        }
    }

    fn new(layout: ChannelLayout, rate: u32, args: &TranscodeArgs) -> Result<Self, Failure> {
        let settings = Ac3Settings {
            sample_rate: rate,
            layout,
            bit_rate: args.audio_bitrate.unwrap_or(Self::usual_rate(layout)),
            dialogue_level: args.dialogue_level.unwrap_or(31),
        };
        let encoder = Ac3Encoder::new(settings).map_err(|error| match error {
            Error::Spec(reason) | Error::Encode(reason) => Failure::unsupported(reason),
            other => other.into(),
        })?;
        Ok(Ac3Packets {
            layout,
            encoder,
            given: 0,
            made: 0,
        })
    }

    fn trim(&self) -> Trim {
        let start = self.encoder.delay();
        let end = self.made.saturating_sub(u64::from(start) + self.given);
        Trim {
            start,
            end: end as u32,
        }
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        self.given += (samples.len() / self.layout.channels()) as u64;
        let frames = self.encoder.encode(samples)?;
        self.add(frames, packets);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        let frames = self.encoder.finish()?;
        self.add(frames, packets);
        Ok(())
    }

    fn add(&mut self, frames: Vec<Vec<u8>>, packets: &mut Vec<Encoded>) {
        let samples = u64::from(self.encoder.frame_samples());
        self.made += frames.len() as u64 * samples;
        packets.extend(frames.into_iter().map(|data| Encoded { data, samples }));
    }
}

/// Makes Opus packets, which are always at [`OPUS_RATE`].
pub struct OpusPackets {
    layout: ChannelLayout,
    encoder: OpusEncoder,
}

impl OpusPackets {
    /// Refuse a sample rate that was asked for and that Opus doesn't have.
    fn check(args: &TranscodeArgs) -> Result<(), Failure> {
        match args.sample_rate.filter(|&rate| rate != OPUS_RATE) {
            Some(rate) => Err(Failure::unsupported(format!(
                "Opus is always at {OPUS_RATE} Hz; leave out `-ar {rate}`"
            ))),
            None => Ok(()),
        }
    }

    /// The speakers for sound of `layout`, chosen as for [AAC](AacPackets::layout_for).
    fn layout_for(layout: ChannelLayout, exact: bool) -> ChannelLayout {
        match layout {
            ChannelLayout::Surround40 if exact => ChannelLayout::Quad,
            ChannelLayout::Stereo21 if exact => ChannelLayout::Surround30,
            ChannelLayout::Surround40 => ChannelLayout::Surround61,
            ChannelLayout::Stereo21 | ChannelLayout::Surround51Side => ChannelLayout::Surround51,
            ChannelLayout::Surround71Wide => ChannelLayout::Surround71,
            same => same,
        }
    }

    fn new(layout: ChannelLayout, args: &TranscodeArgs) -> Result<Self, Failure> {
        let settings = OpusSettings {
            channels: layout.channels() as u8,
            bitrate: args.audio_bitrate.unwrap_or(64_000 * full_channels(layout)),
            mode: OpusMode::Variable,
            frame: OpusFrame::Ms20,
            complexity: OpusComplexity::Normal,
        };
        let encoder = OpusEncoder::new(settings).map_err(|error| match error {
            Error::Spec(reason) | Error::Encode(reason) => Failure::unsupported(reason),
            other => other.into(),
        })?;
        Ok(OpusPackets { layout, encoder })
    }

    fn trim(&self) -> Trim {
        Trim {
            start: self.encoder.head().pre_skip.into(),
            end: self.encoder.padding() as u32,
        }
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        add_opus(self.encoder.encode(samples)?, packets);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        add_opus(self.encoder.finish()?, packets);
        Ok(())
    }
}

fn add_opus(made: Vec<OpusPacket>, packets: &mut Vec<Encoded>) {
    packets.extend(made.into_iter().map(|packet| Encoded {
        data: packet.data,
        samples: packet.samples.into(),
    }));
}

/// Makes Vorbis packets.
pub struct VorbisPackets {
    layout: ChannelLayout,
    encoder: VorbisEncoder,
}

impl VorbisPackets {
    /// The quality when neither it nor a bit rate is asked for, the same as from
    /// ffmpeg: about 112 kb/s for stereo.
    const USUAL_QUALITY: f32 = 3.0;

    /// Refuse a sample rate that was asked for and that the encoder doesn't have.
    fn check(args: &TranscodeArgs) -> Result<(), Failure> {
        match args.sample_rate.filter(|&rate| rate != Self::rate_for(rate)) {
            Some(rate) => Err(Failure::unsupported(format!(
                "the Vorbis encoder has no sample rate of {rate} Hz; the nearest is {} Hz",
                Self::rate_for(rate)
            ))),
            None => Ok(()),
        }
    }

    fn rate_for(rate: u32) -> u32 {
        let rates = vorbis_encoder::SAMPLE_RATES;
        rate.clamp(*rates.start(), *rates.end())
    }

    /// The speakers for sound of `layout`: the same as [for Opus](OpusPackets::layout_for),
    /// which has the same eight.
    fn layout_for(layout: ChannelLayout, exact: bool) -> ChannelLayout {
        OpusPackets::layout_for(layout, exact)
    }

    fn new(layout: ChannelLayout, rate: u32, args: &TranscodeArgs) -> Result<Self, Failure> {
        let settings = VorbisSettings {
            sample_rate: rate,
            layout,
            rate: match (args.audio_bitrate, args.audio_quality) {
                (Some(bits), _) => VorbisRate::Average(bits),
                (_, quality) => VorbisRate::Quality(quality.unwrap_or(Self::USUAL_QUALITY)),
            },
        };
        let encoder = VorbisEncoder::new(settings).map_err(|error| match error {
            Error::Spec(reason) | Error::Encode(reason) => Failure::unsupported(reason),
            other => other.into(),
        })?;
        Ok(VorbisPackets { layout, encoder })
    }

    fn trim(&self) -> Trim {
        Trim {
            start: self.encoder.delay(),
            end: self.encoder.padding(),
        }
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        add_vorbis(self.encoder.encode(samples)?, packets);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        add_vorbis(self.encoder.finish()?, packets);
        Ok(())
    }
}

fn add_vorbis(made: Vec<VorbisPacket>, packets: &mut Vec<Encoded>) {
    packets.extend(made.into_iter().map(|packet| Encoded {
        data: packet.data,
        samples: packet.samples.into(),
    }));
}

/// Makes FLAC frames one at a time, and the stream's facts at the end.
pub struct FlacPackets {
    layout: ChannelLayout,
    encoder: FrameEncoder,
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
            encoder: FrameEncoder::new(layout.channels() as u16, rate, bits)?,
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
        self.quantizer.quantize_all(samples, &mut self.pending);
        let block = BLOCK_SIZE * self.layout.channels();
        let mut pending = std::mem::take(&mut self.pending);
        let whole = pending.len() / block * block;
        for samples in pending[..whole].chunks_exact(block) {
            packets.push(self.frame(samples)?);
        }
        pending.drain(..whole);
        self.pending = pending;
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        if !self.pending.is_empty() {
            let samples = std::mem::take(&mut self.pending);
            packets.push(self.frame(&samples)?);
        }
        self.info.md5 = std::mem::take(&mut self.md5).finish();
        Ok(())
    }

    fn frame(&mut self, samples: &[i32]) -> Result<Encoded, Error> {
        let info = &mut self.info;
        update_md5(&mut self.md5, samples, info.bits_per_sample);
        let data = self.encoder.encode(samples, self.frames)?;
        let size = data.len() as u32;
        info.min_frame_size = if self.frames == 0 { size } else { info.min_frame_size.min(size) };
        info.max_frame_size = info.max_frame_size.max(size);
        let samples = (samples.len() / usize::from(info.channels)) as u64;
        info.total_samples += samples;
        self.frames += 1;
        Ok(Encoded { data, samples })
    }
}

/// Makes ALAC packets of 4096 samples per channel.
pub struct AlacPackets {
    layout: ChannelLayout,
    encoder: AlacEncoder,
    quantizer: Quantizer,
    /// Interleaved samples that don't fill a packet yet.
    pending: Vec<i32>,
}

impl AlacPackets {
    /// The speakers for sound of `layout`, chosen as for [AAC](AacPackets::layout_for).
    fn layout_for(layout: ChannelLayout, exact: bool) -> Result<ChannelLayout, Failure> {
        Ok(match layout {
            ChannelLayout::Quad if exact => ChannelLayout::Surround40,
            ChannelLayout::Stereo21 if exact => ChannelLayout::Surround30,
            ChannelLayout::Quad => ChannelLayout::Surround50,
            ChannelLayout::Stereo21 | ChannelLayout::Surround51Side => ChannelLayout::Surround51,
            // Nothing is to be lost without a word.
            ChannelLayout::Surround71 => {
                return Err(Failure::unsupported(
                    "ALAC's eight channels have no pair at the sides, as 7.1 has; use -c:a flac \
                     to keep all of it, or -ac 7 or -ac 6 to mix it",
                ));
            }
            same => same,
        })
    }

    fn new(layout: ChannelLayout, rate: u32, bits: u8) -> Result<Self, Error> {
        Ok(AlacPackets {
            layout,
            encoder: AlacEncoder::new(layout.channels() as u16, rate, bits)?,
            quantizer: Quantizer::new(u32::from(bits), Dither::None)?,
            pending: Vec::new(),
        })
    }

    fn encode(&mut self, samples: &[f32], packets: &mut Vec<Encoded>) -> Result<(), Error> {
        self.quantizer.quantize_all(samples, &mut self.pending);
        let size = alac::FRAME * self.layout.channels();
        let whole = self.pending.len() / size * size;
        for samples in self.pending[..whole].chunks_exact(size) {
            let data = self.encoder.encode(samples)?;
            packets.push(Encoded { data, samples: alac::FRAME as u64 });
        }
        self.pending.drain(..whole);
        Ok(())
    }

    fn finish(&mut self, packets: &mut Vec<Encoded>) -> Result<(), Error> {
        if !self.pending.is_empty() {
            let samples = (self.pending.len() / self.layout.channels()) as u64;
            packets.push(Encoded { data: self.encoder.encode(&self.pending)?, samples });
            self.pending.clear();
        }
        Ok(())
    }
}

// -------------------------------------------------------------- converting --

/// From the source's channels and rate to the output's.
struct Chain {
    /// The filters of `-af`.
    filters: Option<Mixer>,
    filtered: Vec<f32>,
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
            filters: None,
            filtered: Vec::new(),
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
        if let Some(mixer) = &self.filters {
            self.filtered.clear();
            mixer.process(samples, &mut self.filtered)?;
            samples = &self.filtered;
        }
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
    /// The sound of the last packet, for the codecs of Ogg files. How much of it
    /// is heard can depend on the next one.
    held: Vec<f32>,
    chain: Chain,
    encoder: SoundEncoder,
    /// Samples that the chain is done with.
    ready: Vec<f32>,
    output_rate: u32,
    /// When the first sample that is heard comes.
    start: Option<Duration>,
    /// Whether there is silence in front of it if that is late.
    fills_start: bool,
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
        let filters = match &args.sound_filters {
            Some(filters) => filters.mixer(source.layout).map_err(|reason| {
                Failure::usage(format!("`-af`: {reason}"))
            })?,
            None => None,
        };
        let (filters, layout) = match filters {
            Some((mixer, layout)) => (Some(mixer), layout),
            None => (None, source.layout),
        };
        let filtered = SourceFormat { layout, ..source };
        let mut target = SourceFormat {
            layout: match args.channels {
                Some(n) if usize::from(n) != layout.channels() => layout_for(n)?,
                _ => layout,
            },
            rate: args.sample_rate.unwrap_or(source.rate),
        };
        match codec {
            Codec::Aac => {
                target = SourceFormat {
                    layout: AacPackets::layout_for(target.layout, args.channels.is_some()),
                    rate: AacPackets::rate_for(target.rate),
                };
            }
            Codec::Mp3 => {
                target = SourceFormat {
                    layout: Mp3Packets::layout_for(target.layout),
                    rate: Mp3Packets::rate_for(target.rate),
                };
            }
            // It has the same ones.
            Codec::Mp2 => {
                target = SourceFormat {
                    layout: Mp3Packets::layout_for(target.layout),
                    rate: Mp2Packets::rate_for(target.rate),
                };
            }
            Codec::Opus => {
                target = SourceFormat {
                    layout: OpusPackets::layout_for(target.layout, args.channels.is_some()),
                    rate: OPUS_RATE,
                };
            }
            Codec::Vorbis => {
                target = SourceFormat {
                    layout: VorbisPackets::layout_for(target.layout, args.channels.is_some()),
                    rate: VorbisPackets::rate_for(target.rate),
                };
            }
            Codec::Ac3 => {
                target = SourceFormat {
                    layout: Ac3Packets::layout_for(target.layout),
                    rate: Ac3Packets::rate_for(target.rate),
                };
            }
            Codec::Alac => {
                target.layout = AlacPackets::layout_for(target.layout, args.channels.is_some())?;
            }
            _ => {}
        }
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
            held: Vec::new(),
            chain: Chain { filters, ..Chain::new(filtered, target)? },
            encoder: SoundEncoder::new(codec, target.layout, target.rate, args, bits)?,
            ready: Vec::new(),
            output_rate: target.rate,
            start: None,
            fills_start: args.sound_filters.as_ref().is_some_and(|filters| filters.fills_start),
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
                channels: encoder.layout().channels() as u8,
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

    /// Say that the packets will come with times later by `room` than they have
    /// in the input. Call it before the first one.
    pub fn move_back(&mut self, room: Duration) {
        self.audible.from += room;
        self.audible.to = self.audible.to.map(|to| to + room);
    }

    /// Convert the track's next packet.
    pub fn push(
        &mut self,
        packet: &Packet,
        damage: &mut Damage,
        sink: &mut Sink,
    ) -> Result<(), Failure> {
        self.clock.get_or_insert_with(|| {
            let clock = SampleClock::new(self.source.rate, packet.pts);
            let number = |time| u64::try_from(clock.sample_at(time)).unwrap_or(0);
            self.heard = number(self.audible.from)..self.audible.to.map_or(u64::MAX, number);
            clock
        });
        if is_setup(self.track.codec, &packet.data) {
            return self.start_part(packet, damage, sink);
        }
        self.release(packet, sink)?;
        let clock = self.clock.as_ref().expect("just set");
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
                if matches!(self.track.codec, Codec::Opus | Codec::Vorbis | Codec::Flac) {
                    self.held.extend_from_slice(&samples[repeated * channels..]);
                    return Ok(());
                }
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

    /// Setup data in front of another part of an Ogg file. The sound of the part
    /// before ends at this very sample, whatever its last packet has behind it.
    fn start_part(
        &mut self,
        packet: &Packet,
        damage: &mut Damage,
        sink: &mut Sink,
    ) -> Result<(), Failure> {
        let clock = self.clock.as_ref().expect("set by the first packet");
        let left = clock.sample_at(packet.pts).saturating_sub_unsigned(clock.count());
        let left = u64::try_from(left).unwrap_or(0);
        let held = std::mem::take(&mut self.held);
        let channels = self.source.layout.channels();
        let length = (held.len() / channels) as u64;
        self.sound(&held[..left.min(length) as usize * channels], sink)?;
        self.silence(left.saturating_sub(length), sink)?;
        if let Err(error) = self.decoder.decode(&packet.data) {
            damage.add(packet, &error);
        }
        Ok(())
    }

    /// Take the sound of the packet before `next`.
    fn release(&mut self, next: &Packet, sink: &mut Sink) -> Result<(), Failure> {
        let held = std::mem::take(&mut self.held);
        let clock = self.clock.as_ref().expect("set by the first packet");
        if self.track.codec == Codec::Vorbis && clock.count() == 0 && !held.is_empty() {
            // The first packet is only silence, which is never worth hearing.
            let channels = self.source.layout.channels();
            let length = vorbis::lead_in(clock, (held.len() / channels) as u64, next.pts);
            self.heard.start = self.heard.start.max(length);
            return self.sound(&held[..length as usize * channels], sink);
        }
        self.sound(&held, sink)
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
        let within = |number: u64| (number - first) as usize * channels;
        let samples = &samples[within(from)..within(to)];
        if self.start.is_none() {
            let start = clock.time(from);
            let late = (from as i64).saturating_sub(clock.sample_at(self.audible.from));
            let late = if self.fills_start { late.max(0) as u64 } else { 0 };
            self.start = Some(if late > 0 { self.audible.from } else { start });
            self.lead_in(late, sink)?;
        }
        self.encode(samples, sink)
    }

    /// Silence in front of the first sample.
    fn lead_in(&mut self, mut length: u64, sink: &mut Sink) -> Result<(), Failure> {
        let channels = self.source.layout.channels();
        let zeros = vec![0.0; length.min(SILENCE_BLOCK) as usize * channels];
        while length > 0 {
            let part = length.min(SILENCE_BLOCK);
            self.encode(&zeros[..part as usize * channels], sink)?;
            length -= part;
        }
        Ok(())
    }

    fn encode(&mut self, samples: &[f32], sink: &mut Sink) -> Result<(), Failure> {
        self.chain.process(samples, &mut self.ready)?;
        let mut packets = Vec::new();
        self.encoder.encode(&self.ready, &mut packets)?;
        self.ready.clear();
        self.send(packets, sink)
    }

    /// The last packet was given: convert what is left, and return the final
    /// setup data.
    pub fn finish(&mut self, sink: &mut Sink) -> Result<Vec<u8>, Failure> {
        if !self.held.is_empty() {
            let held = std::mem::take(&mut self.held);
            self.sound(&held, sink)?;
        }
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

    /// What `liteenc -i in.wav OPTIONS out.m4a` asks for.
    fn args(options: &[&str]) -> TranscodeArgs {
        let line = [&["-i", "in.wav"], options, &["out.m4a"]].concat();
        let line: Vec<String> = line.into_iter().map(String::from).collect();
        match parse(&line) {
            Ok(Command::Transcode(args)) => args,
            other => panic!("{options:?}: {other:?}"),
        }
    }

    #[test]
    fn aac_gets_a_rate_and_speakers_that_it_has() {
        for (rate, expected) in [
            (1_000, 7_350),
            (8_000, 8_000),
            (37_800, 44_100),
            (44_100, 44_100),
            (50_000, 64_000),
            (192_000, 96_000),
        ] {
            assert_eq!(AacPackets::rate_for(rate), expected);
        }
        for layout in ChannelLayout::ALL {
            for exact in [false, true] {
                let made = AacPackets::layout_for(layout, exact);
                assert!(made.channels() >= layout.channels());
                let missing = [ChannelLayout::Quad, ChannelLayout::Stereo21];
                assert!(!missing.contains(&made) && made != ChannelLayout::Surround51Side);
                let encoder = AacPackets::new(made, 48_000, &args(&[]));
                assert!(encoder.is_ok(), "{layout:?} as {made:?}");
                if exact && layout != ChannelLayout::Surround61 {
                    assert_eq!(made.channels(), layout.channels());
                }
            }
        }
    }

    #[test]
    fn opus_gets_speakers_that_it_has() {
        for layout in ChannelLayout::ALL {
            for exact in [false, true] {
                let made = OpusPackets::layout_for(layout, exact);
                // A file only says how many channels there are.
                assert_eq!(ChannelLayout::for_channels(made.channels() as u16), Some(made), "{layout:?}");
                assert!(made.channels() >= layout.channels());
                assert!(!exact || made.channels() == layout.channels());
                assert!(OpusPackets::new(made, &args(&[])).is_ok(), "{layout:?} as {made:?}");
            }
        }
    }

    #[test]
    fn vorbis_gets_a_rate_and_speakers_that_it_has() {
        for (rate, expected) in [(4_000, 8_000), (44_100, 44_100), (384_000, 192_000)] {
            assert_eq!(VorbisPackets::rate_for(rate), expected);
        }
        for layout in ChannelLayout::ALL {
            for exact in [false, true] {
                let made = VorbisPackets::layout_for(layout, exact);
                assert!(!exact || made.channels() == layout.channels());
                assert!(VorbisPackets::new(made, 48_000, &args(&[])).is_ok(), "{layout:?} as {made:?}");
            }
        }
    }

    #[test]
    fn aac_has_a_usual_bit_rate_for_every_format() {
        for (layout, rate, expected) in [
            (ChannelLayout::Mono, 48_000, 64_000),
            (ChannelLayout::Stereo, 44_100, 128_000),
            (ChannelLayout::Surround51, 48_000, 320_000),
            (ChannelLayout::Stereo, 32_000, 96_000),
            (ChannelLayout::Mono, 8_000, 12_000),
        ] {
            assert_eq!(AacPackets::usual_rate(layout, rate), expected);
        }
        for rate in AacPackets::RATES {
            assert!(AacPackets::new(ChannelLayout::Surround71, rate, &args(&[])).is_ok());
        }
    }

    #[test]
    fn aac_says_what_is_not_heard() {
        for samples in [0, 1, 1023, 1024, 1025, 5000] {
            let mut encoder = AacPackets::new(ChannelLayout::Stereo, 48_000, &args(&[])).unwrap();
            assert_eq!(encoder.trim(), Trim { start: 1024, end: 0 });
            let mut packets = Vec::new();
            for part in vec![0.1; 2 * samples].chunks(2 * 700) {
                encoder.encode(part, &mut packets).unwrap();
            }
            encoder.finish(&mut packets).unwrap();
            let made: u64 = packets.iter().map(|packet| packet.samples).sum();
            let trim = encoder.trim();
            assert_eq!(made, 1024 + samples as u64 + u64::from(trim.end));
            assert!(trim.end < 1024);
        }
    }

    #[test]
    fn mp3_gets_a_rate_and_speakers_that_it_has() {
        for (rate, expected) in [
            (1_000, 8_000),
            (11_025, 11_025),
            (18_000, 16_000),
            (37_800, 32_000),
            (44_100, 44_100),
            (192_000, 48_000),
        ] {
            assert_eq!(Mp3Packets::rate_for(rate), expected);
        }
        for layout in ChannelLayout::ALL {
            let made = Mp3Packets::layout_for(layout);
            assert_eq!(made.channels(), layout.channels().min(2), "{layout:?}");
        }
    }

    #[test]
    fn mp3_has_a_usual_bit_rate_for_every_format() {
        for (layout, rate, expected) in [
            (ChannelLayout::Mono, 48_000, 64_000),
            (ChannelLayout::Stereo, 32_000, 128_000),
            (ChannelLayout::Stereo, 22_050, 64_000),
            (ChannelLayout::Mono, 8_000, 16_000),
        ] {
            assert_eq!(Mp3Packets::usual_rate(layout, rate), expected);
        }
        for rate in mp3::SAMPLE_RATES {
            for layout in [ChannelLayout::Mono, ChannelLayout::Stereo] {
                assert!(Mp3Packets::new(layout, rate, &args(&[])).is_ok(), "{layout:?} {rate}");
            }
        }
    }

    #[test]
    fn mp3_says_what_is_not_heard() {
        for (rate, samples) in [(44_100, 0), (44_100, 1), (48_000, 1152), (32_000, 5000), (8_000, 577)] {
            let mut encoder = Mp3Packets::new(ChannelLayout::Stereo, rate, &args(&[])).unwrap();
            assert_eq!(encoder.trim(), Trim { start: 1105, end: 0 });
            let mut packets = Vec::new();
            for part in vec![0.1; 2 * samples].chunks(2 * 700) {
                encoder.encode(part, &mut packets).unwrap();
            }
            encoder.finish(&mut packets).unwrap();
            let made: u64 = packets.iter().map(|packet| packet.samples).sum();
            let trim = encoder.trim();
            assert_eq!(made, 1105 + samples as u64 + u64::from(trim.end));
            assert!(trim.end < 1152 + 529, "{samples} samples end with {}", trim.end);
        }
    }

    #[test]
    fn ac3_gets_a_rate_and_speakers_that_it_has() {
        for (rate, expected) in
            [(8_000, 32_000), (37_800, 32_000), (44_100, 44_100), (46_000, 44_100), (96_000, 48_000)]
        {
            assert_eq!(Ac3Packets::rate_for(rate), expected);
        }
        for layout in ChannelLayout::ALL {
            let made = Ac3Packets::layout_for(layout);
            assert_eq!(made.channels(), layout.channels().min(6), "{layout:?}");
            for rate in ac3::SAMPLE_RATES {
                assert!(Ac3Packets::new(made, rate, &args(&[])).is_ok(), "{layout:?} {rate}");
            }
        }
    }

    #[test]
    fn ac3_has_the_usual_bit_rates() {
        for (layout, expected) in [
            (ChannelLayout::Mono, 96_000),
            (ChannelLayout::Stereo, 192_000),
            (ChannelLayout::Stereo21, 192_000),
            (ChannelLayout::Surround30, 320_000),
            (ChannelLayout::Quad, 384_000),
            (ChannelLayout::Surround50, 448_000),
            (ChannelLayout::Surround51, 448_000),
        ] {
            assert_eq!(Ac3Packets::usual_rate(layout), expected, "{layout:?}");
        }
    }

    #[test]
    fn ac3_says_what_is_not_heard() {
        for samples in [0, 1, 1280, 1281, 5000] {
            let mut encoder = Ac3Packets::new(ChannelLayout::Stereo, 48_000, &args(&[])).unwrap();
            assert_eq!(encoder.trim(), Trim { start: 256, end: 0 });
            let mut packets = Vec::new();
            for part in vec![0.1; 2 * samples].chunks(2 * 700) {
                encoder.encode(part, &mut packets).unwrap();
            }
            encoder.finish(&mut packets).unwrap();
            let made: u64 = packets.iter().map(|packet| packet.samples).sum();
            let trim = encoder.trim();
            assert_eq!(made, 256 + samples as u64 + u64::from(trim.end));
            assert!(trim.end < 1536, "{samples} samples end with {}", trim.end);
        }
    }

    #[test]
    fn flac_takes_no_more_bits_than_the_source_has() {
        let bits = |size: Option<&str>, source_bits| {
            let args = args(&size.map_or(vec![], |size| vec!["-c:a", "flac", "-sample_fmt", size]));
            match SoundEncoder::new(Codec::Flac, ChannelLayout::Mono, 8_000, &args, source_bits) {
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
        assert_eq!(bits(Some("s16"), None), 16);
        assert_eq!(bits(Some("s32"), Some(16)), 24);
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
