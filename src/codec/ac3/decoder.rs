//! From packets to samples: which frames belong together, and which channel
//! of which frame each speaker plays.

use std::ops::Range;

use super::frame::{gain, Frame};
use super::header::{is_intact, FrameHeader, StreamType, BLOCK, SYNC_WORD};
use super::mantissas::Noise;
use super::transform::{synthesize, Overlap};
use crate::audio::Speaker;
use crate::Error;

/// The sound of one packet.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBlock {
    /// The speaker of each plane, in the order of the bits in a WAV speaker
    /// mask, which is that of all layouts in this crate.
    pub speakers: Vec<Speaker>,
    /// One for each speaker; full scale is ±1.0.
    pub planes: Vec<Vec<f32>>,
    pub sample_rate: u32,
}

/// What to do with the gains that a frame has to make loud sound softer and
/// soft sound louder, clause 6.7.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DynamicRange {
    /// Leave the sound as it was encoded.
    Full,
    /// Use the gains of each block, `dynrng`. This is what the standard wants
    /// from a decoder that is not told otherwise.
    #[default]
    Line,
    /// Use the gain of the frame for a very narrow range, `compr`, if it has
    /// one, and those of the blocks otherwise.
    Heavy,
}

/// All speakers there are, in the order of their bits.
const SPEAKERS: [Speaker; 9] = [
    Speaker::FrontLeft,
    Speaker::FrontRight,
    Speaker::FrontCentre,
    Speaker::LowFrequency,
    Speaker::BackLeft,
    Speaker::BackRight,
    Speaker::BackCentre,
    Speaker::SideLeft,
    Speaker::SideRight,
];

fn place(speaker: Speaker) -> usize {
    SPEAKERS.iter().position(|&s| s == speaker).unwrap_or(0)
}

/// A decoder for AC-3 and E-AC-3.
pub struct Ac3Decoder {
    range: DynamicRange,
    dialogue_level: Option<u8>,
    noise: bool,
    /// For each of [`SPEAKERS`].
    overlaps: Box<[Overlap; 9]>,
    /// Which of them were in the last packet.
    present: [bool; SPEAKERS.len()],
    damaged: u64,
}

impl Default for Ac3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// One frame of a packet that is played.
struct Part<'a> {
    header: FrameHeader,
    data: &'a [u8],
    /// The speaker of each of its channels.
    speakers: Vec<Speaker>,
}

/// The frames that are played at the same time: one that stands alone, and
/// those with more channels for it.
struct Moment<'a> {
    parts: Vec<Part<'a>>,
    samples: usize,
    /// Whether its first frame is damaged, so that there is nothing to play.
    damaged: bool,
    /// Whether one of the others is, so that channels may be missing.
    incomplete: bool,
}

fn damaged(what: &str) -> Error {
    Error::Decode(format!("AC-3: {what}"))
}

impl Ac3Decoder {
    pub fn new() -> Self {
        Ac3Decoder {
            range: DynamicRange::default(),
            dialogue_level: None,
            noise: true,
            overlaps: Box::new([[0.0; BLOCK]; 9]),
            present: [false; SPEAKERS.len()],
            damaged: 0,
        }
    }

    pub fn set_dynamic_range(&mut self, range: DynamicRange) {
        self.range = range;
    }

    /// Makes all programmes equally loud, clause 6.6: dialogue comes out
    /// `level` dB below full scale, with 31 for the level the standard has in
    /// mind. With `None`, as at first, it is as loud as it was encoded.
    pub fn set_dialogue_level(&mut self, level: Option<u8>) {
        self.dialogue_level = level;
    }

    /// Whether to put noise where the encoder has left out sound, as is
    /// normal. Each decoder has noise of its own, so without it the output
    /// can be compared with that of another.
    pub fn set_noise(&mut self, noise: bool) {
        self.noise = noise;
    }

    /// Forgets the sound before, as after a jump to another place.
    pub fn reset(&mut self) {
        self.overlaps.iter_mut().for_each(|overlap| overlap.fill(0.0));
    }

    /// Frames that were damaged, and so are silent or miss channels.
    pub fn damaged_frames(&self) -> u64 {
        self.damaged
    }

    /// Decodes a packet: a frame that stands alone with those that add
    /// channels to it, or several such groups one after the other.
    ///
    /// Only the first programme is decoded, if there are more. A packet
    /// without a single good frame is an error, and the next one is decoded as
    /// if this one had been silent. If only some of its frames are damaged,
    /// those are silent.
    pub fn decode(&mut self, packet: &[u8]) -> Result<AudioBlock, Error> {
        // Some files have the two bytes of each word in the wrong order.
        if packet.starts_with(&[SYNC_WORD[1], SYNC_WORD[0]]) {
            let swapped: Vec<u8> =
                packet.as_chunks::<2>().0.iter().flat_map(|&[a, b]| [b, a]).collect();
            return self.decode(&swapped);
        }
        let result = self.decode_packet(packet);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn decode_packet(&mut self, packet: &[u8]) -> Result<AudioBlock, Error> {
        let moments = self.split(packet)?;
        // What a damaged frame says about itself counts for nothing.
        let Some(first) = moments.iter().find(|moment| !moment.damaged) else {
            self.damaged += moments.len() as u64;
            return Err(damaged("the frame is damaged"));
        };
        let sample_rate = first.parts[0].header.sample_rate;
        let mut present = [false; SPEAKERS.len()];
        for moment in moments.iter().filter(|moment| !moment.damaged) {
            if moment.parts[0].header.sample_rate != sample_rate {
                return Err(damaged("the sample rate changes within a packet"));
            }
            for &speaker in moment.parts.iter().flat_map(|part| &part.speakers) {
                present[place(speaker)] = true;
            }
        }
        if moments.iter().any(|moment| moment.damaged || moment.incomplete) {
            // The channels that are lost are silent. If they were not there,
            // the sound would have another layout for a moment.
            for (present, before) in present.iter_mut().zip(self.present) {
                *present |= before;
            }
        }
        let samples = moments.iter().map(|moment| moment.samples).sum();
        let mut planes: [Vec<f32>; SPEAKERS.len()] =
            std::array::from_fn(|i| if present[i] { vec![0.0; samples] } else { Vec::new() });
        let mut start = 0;
        let mut good = false;
        for moment in moments {
            let span = start..start + moment.samples;
            start = span.end;
            if !moment.damaged && self.play(&moment, &mut planes, span.clone()).is_some() {
                good = true;
                continue;
            }
            // The frame before does not ring into the silence, as there is
            // no telling how the block would have gone on.
            self.damaged += 1;
            self.reset();
            for plane in planes.iter_mut().filter(|plane| !plane.is_empty()) {
                plane[span.clone()].fill(0.0);
            }
        }
        if !good {
            return Err(damaged("the frame is damaged"));
        }
        // Whoever has nothing to play now has no sound to go on with later.
        for (overlap, _) in self.overlaps.iter_mut().zip(present).filter(|(_, p)| !p) {
            overlap.fill(0.0);
        }
        self.present = present;
        Ok(AudioBlock {
            speakers: SPEAKERS.into_iter().zip(present).filter(|s| s.1).map(|s| s.0).collect(),
            planes: planes.into_iter().filter(|plane| !plane.is_empty()).collect(),
            sample_rate,
        })
    }

    /// Finds the frames of the first programme in a packet.
    fn split<'a>(&mut self, packet: &'a [u8]) -> Result<Vec<Moment<'a>>, Error> {
        let mut moments: Vec<Moment> = Vec::new();
        let mut rest = packet;
        // Whether the last independent frame was one of the first programme.
        let mut ours = false;
        // The number that the next dependent frame has at least.
        let mut number = 0;
        while let Some(header) = FrameHeader::parse(rest) {
            let Some((data, after)) = rest.split_at_checked(header.length) else {
                break;
            };
            rest = after;
            let speakers = header.speakers();
            if header.stream_type == StreamType::Independent {
                ours = header.substream == 0;
                number = 0;
                if ours {
                    let samples = header.samples() as usize;
                    let damaged = !is_intact(data);
                    let speakers = speakers.unwrap_or_default();
                    let parts = vec![Part { header, data, speakers }];
                    moments.push(Moment { parts, samples, damaged, incomplete: false });
                }
                continue;
            }
            let Some(moment) = moments.last_mut().filter(|_| ours) else {
                continue;
            };
            if !is_intact(data) {
                self.damaged += 1;
                moment.incomplete = true;
                continue;
            }
            // If the numbers start over, the frame that this one depends on
            // is damaged so that it does not look like one that stands alone.
            if header.substream < number {
                ours = false;
                continue;
            }
            number = header.substream + 1;
            let main = &moment.parts[0].header;
            if (main.sample_rate, main.blocks) != (header.sample_rate, header.blocks) {
                continue;
            }
            if let Some(speakers) = speakers {
                moment.parts.push(Part { header, data, speakers });
            }
        }
        let Some(last) = moments.last_mut() else {
            return Err(damaged("there is no whole frame in the packet"));
        };
        // What is left over may have been a frame with more channels.
        last.incomplete |= !rest.is_empty();
        Ok(moments)
    }

    /// Decodes the frames of one moment into `span` of the planes.
    fn play(
        &mut self,
        moment: &Moment,
        planes: &mut [Vec<f32>; SPEAKERS.len()],
        span: Range<usize>,
    ) -> Option<()> {
        for (number, part) in moment.parts.iter().enumerate() {
            let later = &moment.parts[number + 1..];
            // The channels that no later frame has a better version of.
            let channels: Vec<(usize, usize)> = part
                .speakers
                .iter()
                .enumerate()
                .filter(|(_, speaker)| !later.iter().any(|part| part.speakers.contains(speaker)))
                .map(|(index, &speaker)| (index, place(speaker)))
                .collect();
            if channels.is_empty() {
                continue;
            }
            // The frame's own checksum starts its noise.
            let seed = part.data.iter().rev().take(4).fold(0, |s, &b| s << 8 | u32::from(b));
            let noise = self.noise.then(|| Noise::new(seed));
            let mut frame = Frame::new(part.data, &part.header, noise)?;
            for block in 0..usize::from(part.header.blocks) {
                frame.read_block()?;
                let start = span.start + block * BLOCK;
                for &(index, place) in &channels {
                    let out = planes[place][start..].first_chunk_mut()?;
                    synthesize(
                        frame.spectrum(index),
                        self.gain(&part.header, &frame, index),
                        frame.is_short(index),
                        &mut self.overlaps[place],
                        out,
                    );
                }
            }
        }
        Some(())
    }

    /// How much louder a channel gets.
    fn gain(&self, header: &FrameHeader, frame: &Frame, index: usize) -> f32 {
        let programme = usize::from(header.channel_mode == 0 && index == 1);
        let range = match (self.range, header.heavy_gain[programme]) {
            (DynamicRange::Full, _) => 1.0,
            (DynamicRange::Heavy, Some(code)) => gain(code, 4),
            _ => frame.gain(index),
        };
        let level = match self.dialogue_level {
            Some(level) => {
                let louder = f32::from(header.dialogue_level[programme]) - f32::from(level);
                10f32.powf(louder / 20.0)
            }
            None => 1.0,
        };
        range * level
    }
}
