//! An AAC decoder: ISO/IEC 14496-3, subpart 4, the general audio coder, for
//! audio object type 2 (LC) with 1024-sample frames. `raw_data_block()`
//! (section 4.4.2.1, table 4.3) with its single channel, channel pair, LFE,
//! data stream, program config, fill and end elements. HE-AAC is the same with
//! more in the fill elements: [`sbr`] makes the upper half of the spectrum from
//! it, at twice the rate, and [`ps`] a second channel.
//!
//! The output is float samples where full scale is ±1.0, interleaved in the
//! channel order of the layout: mono; FL FR; FL FR FC; FL FR FC BC;
//! FL FR FC BL BR; FL FR FC LFE BL BR; FL FR FC LFE BL BR SL SR. A program
//! config element with an unusual layout gives its channels in the order it
//! lists them.

pub(super) mod bits;
pub(super) mod config;
pub(super) mod filterbank;
pub(super) mod huffman;
pub(super) mod huffman_tables;
pub(super) mod ics;
pub(super) mod ps;
pub(crate) mod sbr;
pub(super) mod spectrum;
pub(super) mod tables;

use bits::BitReader;
use config::{read_program_config, DecoderConfig, ElementKind, Replication};
use filterbank::ChannelFilter;
use ics::{ChannelStream, IcsInfo, MAX_BANDS};
use sbr::{Place, Sbr};
use spectrum::{MidSideMask, NoiseGenerator};

use crate::avx2::{self, Kernel};
use crate::Error;

/// Samples per channel in one frame.
pub const FRAME_LENGTH: usize = 1024;

/// One decoded frame.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBlock {
    /// Interleaved, `channels` samples per instant, 1024 instants or with HE-AAC
    /// 2048, in the layout's channel order; full scale is ±1.0.
    pub samples: Vec<f32>,
    pub channels: u16,
    pub sample_rate: u32,
}

/// Syntax element ids (table 4.85).
const ID_SCE: u32 = 0;
const ID_CPE: u32 = 1;
const ID_CCE: u32 = 2;
const ID_LFE: u32 = 3;
const ID_DSE: u32 = 4;
const ID_PCE: u32 = 5;
const ID_FIL: u32 = 6;
const ID_END: u32 = 7;

/// Extension payload types that carry SBR data (table 4.121).
const EXT_SBR_DATA: u32 = 13;
const EXT_SBR_DATA_CRC: u32 = 14;

/// A channel element read from a frame, before any tool has run.
enum Element {
    /// A single channel or LFE element.
    Single {
        kind: ElementKind,
        tag: u8,
        stream: Box<ChannelStream>,
        sbr: Option<Place>,
    },
    Pair(Box<PairElement>),
}

/// A channel pair element.
struct PairElement {
    tag: u8,
    mask: MidSideMask,
    left: ChannelStream,
    right: ChannelStream,
    sbr: Option<Place>,
}

impl Element {
    fn kind(&self) -> ElementKind {
        match self {
            Element::Single { kind, .. } => *kind,
            Element::Pair(_) => ElementKind::Pair,
        }
    }

    fn tag(&self) -> u8 {
        match self {
            Element::Single { tag, .. } => *tag,
            Element::Pair(pair) => pair.tag,
        }
    }

    /// Where its payload for spectral band replication is.
    fn sbr(&mut self) -> &mut Option<Place> {
        match self {
            Element::Single { sbr, .. } => sbr,
            Element::Pair(pair) => &mut pair.sbr,
        }
    }
}

fn damaged(what: &str) -> Error {
    Error::Decode(format!("AAC {what}"))
}

pub struct AacDecoder {
    config: DecoderConfig,
    /// Filter bank state of each output channel.
    filters: Vec<ChannelFilter>,
    /// Spectral band replication of each element of the layout, if the stream has
    /// it.
    sbr: Vec<Sbr>,
    generator: NoiseGenerator,
}

/// The rate and the number of channels that a stream has once it is decoded, from
/// its setup data and its first packet. The packets of HE-AAC can have spectral band
/// replication in them without a word about it in the setup data. `None` for a
/// stream that this decoder doesn't play.
pub fn output_format(audio_specific_config: &[u8], first_packet: &[u8]) -> Option<(u32, u8)> {
    let mut decoder = AacDecoder::new(audio_specific_config).ok()?;
    // Of a damaged packet nothing is known but what the setup data says.
    let mut elements = decoder.read_elements(first_packet).unwrap_or_default();
    decoder.decide_replication(&mut elements);
    Some((decoder.sample_rate(), decoder.channels().try_into().ok()?))
}

impl AacDecoder {
    /// From the AudioSpecificConfig bytes (MP4 `esds`, MKV CodecPrivate).
    pub fn new(audio_specific_config: &[u8]) -> Result<Self, Error> {
        let config = DecoderConfig::parse(audio_specific_config)?;
        let mut decoder = AacDecoder {
            filters: vec![ChannelFilter::new(); config.channels],
            config,
            sbr: Vec::new(),
            generator: NoiseGenerator::new(),
        };
        decoder.start_replication();
        Ok(decoder)
    }

    /// Makes the state for spectral band replication, if it is certain.
    fn start_replication(&mut self) {
        let Replication::Always { is_half } = self.config.replication else {
            return;
        };
        let config = &self.config;
        let rate = 2 * config.sample_rate;
        let new = |channels| Sbr::new(channels, config.frame, rate, is_half, config.may_split);
        self.sbr = config.slots.iter().map(|slot| new(slot.kind.channels())).collect();
    }

    /// Finds out whether a stream whose setup data doesn't say has spectral band
    /// replication: if its first frame has data for it.
    fn decide_replication(&mut self, elements: &mut [Element]) {
        if let Replication::AsFound { is_half } = self.config.replication {
            self.config.replication = match elements.iter_mut().any(|e| e.sbr().is_some()) {
                true => Replication::Always { is_half },
                false => Replication::Never,
            };
            self.start_replication();
        }
    }

    /// Starts the generator behind noise bands (4.6.13) at `state`. The
    /// standard leaves the generator to each decoder, so two decoders differ
    /// in those bands. Comparing this one's samples with another's takes the
    /// same start.
    pub fn set_noise_start(&mut self, state: u32) {
        self.generator = NoiseGenerator::starting_at(state);
    }

    /// The rate of the output. HE-AAC has twice that of its core. Where the setup
    /// data doesn't say that a stream is HE-AAC, this is known from the first block
    /// on.
    pub fn sample_rate(&self) -> u32 {
        match self.config.replication {
            Replication::Always { is_half: false } => 2 * self.config.sample_rate,
            _ => self.config.sample_rate,
        }
    }

    /// The channels of the output, with the same reservation: HE-AAC makes two of
    /// one, unless the setup data says that it has no parametric stereo.
    pub fn channels(&self) -> u16 {
        match self.config.replication {
            Replication::Always { .. } if self.config.may_split => 2,
            _ => self.config.channels as u16,
        }
    }

    /// One raw_data_block (one MP4/MKV packet, or one ADTS frame's payload).
    ///
    /// A damaged block is an error, and the next block is decoded as if this
    /// one had been silent.
    pub fn decode(&mut self, raw_data_block: &[u8]) -> Result<AudioBlock, Error> {
        let result = self.decode_block(raw_data_block);
        if result.is_err() {
            for filter in &mut self.filters {
                filter.reset();
            }
            self.sbr.iter_mut().for_each(Sbr::reset);
        }
        result
    }

    fn decode_block(&mut self, data: &[u8]) -> Result<AudioBlock, Error> {
        let mut elements = self.read_elements(data)?;
        let slots = self.match_slots(&elements)?;
        // Inverse quantisation can still find a damaged value, so it runs for
        // every channel before any decoder state changes.
        let mut spectra = Vec::with_capacity(elements.len());
        for element in &elements {
            spectra.push(match element {
                Element::Single { stream, .. } => (spectrum::dequantise(stream)?, Vec::new()),
                Element::Pair(pair) => (
                    spectrum::dequantise(&pair.left)?,
                    spectrum::dequantise(&pair.right)?,
                ),
            });
        }

        let channels = self.config.channels;
        let mut planes = vec![0f32; channels * FRAME_LENGTH];
        let mut emit = |filter: &mut ChannelFilter,
                        stream: &ChannelStream,
                        spectrum: &[f32],
                        channel: usize| {
            let plane = &mut planes[channel * FRAME_LENGTH..][..FRAME_LENGTH];
            filter.synthesise(stream.info.sequence, stream.info.kbd, spectrum, plane);
        };

        for ((element, &slot), (mut spectrum, mut right_spectrum)) in
            elements.iter().zip(&slots).zip(spectra)
        {
            let outputs = self.config.slots[slot].outputs;
            match element {
                Element::Single { stream, .. } => {
                    spectrum::noise(&mut spectrum, stream, &mut self.generator);
                    spectrum::temporal_noise_shaping(&mut spectrum, stream);
                    let channel = outputs[0];
                    emit(&mut self.filters[channel], stream, &spectrum, channel);
                }
                Element::Pair(pair) => {
                    let PairElement {
                        mask, left, right, ..
                    } = pair.as_ref();
                    let left_spectrum = &mut spectrum;
                    spectrum::mid_side(left_spectrum, &mut right_spectrum, left, right, mask);
                    spectrum::noise(left_spectrum, left, &mut self.generator);
                    spectrum::noise(&mut right_spectrum, right, &mut self.generator);
                    spectrum::intensity(left_spectrum, &mut right_spectrum, right, mask);
                    spectrum::temporal_noise_shaping(left_spectrum, left);
                    spectrum::temporal_noise_shaping(&mut right_spectrum, right);
                    let [first, second] = outputs;
                    emit(&mut self.filters[first], left, left_spectrum, first);
                    emit(&mut self.filters[second], right, &right_spectrum, second);
                }
            }
        }

        self.decide_replication(&mut elements);
        self.replicate(data, &mut elements, &slots, &mut planes);
        let channels = self.channels();
        Ok(AudioBlock {
            samples: interleave(&planes, channels.into()),
            channels,
            sample_rate: self.sample_rate(),
        })
    }

    /// Spectral band replication: makes `planes` twice as long, if the stream has
    /// it, and two channels of one.
    fn replicate(
        &mut self,
        data: &[u8],
        elements: &mut [Element],
        slots: &[usize],
        planes: &mut Vec<f32>,
    ) {
        let Replication::Always { is_half } = self.config.replication else {
            return;
        };
        let frame = self.config.frame;
        let long = if is_half { frame } else { 2 * frame };
        let mut whole = vec![0f32; self.channels() as usize * long];
        for (element, &slot) in elements.iter_mut().zip(slots) {
            let channels = element.kind().channels();
            let outputs = self.config.slots[slot].outputs;
            let core = outputs.map(|channel| &planes[channel * frame..][..frame]);
            let mut outs: Vec<&mut [f32]> = whole.chunks_mut(long).collect();
            let places = if self.config.may_split { [0, 1] } else { outputs };
            let out = match channels {
                1 if !self.config.may_split => &mut outs[outputs[0]..=outputs[0]],
                _ => {
                    let Ok(pair) = outs.get_disjoint_mut(places) else {
                        unreachable!("two channels have places of their own");
                    };
                    &mut pair.map(|out| &mut **out)[..]
                }
            };
            // A damaged payload costs the frame its high band and no more.
            let _ = self.sbr[slot].frame(data, *element.sbr(), &core[..channels], out);
        }
        *planes = whole;
    }

    /// Read every element of a `raw_data_block()` up to its end element.
    fn read_elements(&self, data: &[u8]) -> Result<Vec<Element>, Error> {
        let sampling_index = self.config.sampling_index;
        let mut r = BitReader::new(data);
        let mut elements = Vec::new();
        loop {
            match r.read(3)? {
                id @ (ID_SCE | ID_LFE) => {
                    if elements.len() >= self.config.slots.len() {
                        return Err(damaged("frame has more channel elements than its layout"));
                    }
                    let tag = r.read(4)? as u8;
                    let stream = ChannelStream::read(&mut r, None, sampling_index)?;
                    let kind = if id == ID_SCE { ElementKind::Single } else { ElementKind::Lfe };
                    elements.push(Element::Single { kind, tag, stream: Box::new(stream), sbr: None });
                }
                ID_CPE => {
                    if elements.len() >= self.config.slots.len() {
                        return Err(damaged("frame has more channel elements than its layout"));
                    }
                    elements.push(read_pair(&mut r, sampling_index)?);
                }
                ID_CCE => {
                    return Err(Error::Decode(
                        "AAC coupling channel elements are not decoded".into(),
                    ))
                }
                ID_DSE => {
                    // data_stream_element: tag, align flag, count, bytes.
                    r.skip(4)?;
                    let align = r.read_bit()?;
                    let mut count = r.read(8)? as usize;
                    if count == 255 {
                        count += r.read(8)? as usize;
                    }
                    if align {
                        r.byte_align()?;
                    }
                    r.skip(8 * count)?;
                }
                ID_PCE => {
                    read_program_config(&mut r)?;
                }
                ID_FIL => {
                    let mut count = r.read(4)? as usize;
                    if count == 15 {
                        count += r.read(8)? as usize;
                        count -= 1;
                    }
                    if count > 0 {
                        let extension_type = r.read(4)?;
                        let bits = 8 * count - 4;
                        if extension_type == EXT_SBR_DATA || extension_type == EXT_SBR_DATA_CRC {
                            // It belongs to the element before it.
                            if let Some(element) = elements.last_mut() {
                                *element.sbr() = Some(Place {
                                    start: r.position(),
                                    bits,
                                    checked: extension_type == EXT_SBR_DATA_CRC,
                                });
                            }
                        }
                        r.skip(bits)?;
                    }
                }
                ID_END => break,
                _ => unreachable!("a 3-bit id is at most 7"),
            }
        }
        Ok(elements)
    }

    /// Pair each element with the layout slot it fills. Fixed channel
    /// configurations match by order and kind, a program config element by
    /// kind and tag.
    fn match_slots(&self, elements: &[Element]) -> Result<Vec<usize>, Error> {
        let slots = &self.config.slots;
        if elements.len() != slots.len() {
            return Err(damaged(&format!(
                "frame has {} channel elements, its layout {}",
                elements.len(),
                slots.len()
            )));
        }
        let mut matched = Vec::with_capacity(elements.len());
        let mut taken = vec![false; slots.len()];
        for (index, element) in elements.iter().enumerate() {
            let found = match slots[index].tag {
                None => (slots[index].kind == element.kind()).then_some(index),
                Some(_) => slots.iter().enumerate().position(|(i, s)| {
                    !taken[i] && s.kind == element.kind() && s.tag == Some(element.tag())
                }),
            };
            let Some(i) = found else {
                return Err(damaged("frame's channel elements do not match its layout"));
            };
            taken[i] = true;
            matched.push(i);
        }
        Ok(matched)
    }
}

/// One sample of each channel, then the next of each. `planes` has all samples of
/// a channel together.
fn interleave(planes: &[f32], channels: usize) -> Vec<f32> {
    let mut samples = vec![0f32; planes.len()];
    let length = planes.len() / channels;
    if channels == 2 {
        let (left, right) = planes.split_at(length);
        avx2::run(Pairs { left, right, out: samples.as_chunks_mut().0 });
        return samples;
    }
    for (channel, plane) in planes.chunks(length).enumerate() {
        for (out, &sample) in samples[channel..].iter_mut().step_by(channels).zip(plane) {
            *out = sample;
        }
    }
    samples
}

struct Pairs<'a> {
    left: &'a [f32],
    right: &'a [f32],
    out: &'a mut [[f32; 2]],
}

impl Kernel for Pairs<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for ((out, &left), &right) in self.out.iter_mut().zip(self.left).zip(self.right) {
            *out = [left, right];
        }
    }
}

/// `channel_pair_element()`, after its id.
fn read_pair(r: &mut BitReader<'_>, sampling_index: usize) -> Result<Element, Error> {
    let tag = r.read(4)? as u8;
    let common_window = r.read_bit()?;
    if !common_window {
        let left = ChannelStream::read(r, None, sampling_index)?;
        let right = ChannelStream::read(r, None, sampling_index)?;
        return Ok(Element::Pair(Box::new(PairElement {
            tag,
            mask: MidSideMask::none(right.info.group_lengths.len()),
            left,
            right,
            sbr: None,
        })));
    }
    let info = IcsInfo::read(r, sampling_index)?;
    let groups = info.group_lengths.len();
    let mask = match r.read(2)? {
        0 => MidSideMask::none(groups),
        1 => {
            let mut used = vec![[false; MAX_BANDS]; groups];
            for group in used.iter_mut() {
                for band in group.iter_mut().take(info.max_sfb) {
                    *band = r.read_bit()?;
                }
            }
            MidSideMask { used }
        }
        2 => MidSideMask {
            used: vec![[true; MAX_BANDS]; groups],
        },
        _ => return Err(damaged("ms_mask_present 3 is reserved")),
    };
    let left = ChannelStream::read(r, Some(&info), sampling_index)?;
    let right = ChannelStream::read(r, Some(&info), sampling_index)?;
    Ok(Element::Pair(Box::new(PairElement {
        tag,
        mask,
        left,
        right,
        sbr: None,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_take_turns() {
        for channels in 1..=6 {
            let planes: Vec<f32> = (0..channels)
                .flat_map(|channel| (0..FRAME_LENGTH).map(move |n| (n * channels + channel) as f32))
                .collect();
            let expected: Vec<f32> = (0..channels * FRAME_LENGTH).map(|place| place as f32).collect();
            assert_eq!(interleave(&planes, channels), expected);
        }
    }
}
