//! A Vorbis encoder of our own, after the "Vorbis I specification" of the
//! Xiph.Org Foundation. It is the counterpart of
//! [`VorbisDecoder`](super::VorbisDecoder).
//!
//! 1. [`plan`] cuts the sound into long blocks, and short ones around sudden
//!    onsets.
//! 2. [`transform`] gives their spectra, and [`listen`] works out with a model
//!    of the ear how audible noise is along them.
//! 3. [`track`] turns that into the best step for every line, at a given price
//!    of a bit, which comes from [`rate`].
//! 4. [`floor`] draws these steps with a few straight lines.
//! 5. [`residue`] rounds the lines to whole steps, up or down, whatever is
//!    cheapest with the codebooks there are. A pair of channels is rounded and
//!    sent together.
//!
//! The codebooks in [`tables`] are our own. They were trained with this encoder
//! on recordings that are free to use.

mod bits;
mod book;
mod floor;
mod headers;
mod listen;
mod plan;
mod rate;
mod residue;
mod set;
mod tables;
mod track;
mod transform;

use bits::BitWriter;
use floor::{Drawer, Points};
use listen::{Tools, AFTER, BEFORE};
use plan::{Plan, Sizes, AHEAD, LONGEST};
use rate::RateControl;
use set::Set;
use track::{Block, Track};
use transform::Analysis;

use crate::audio::{ChannelLayout, Speaker};
use crate::Error;

/// The sample rates the encoder is made for.
pub const SAMPLE_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;
/// Average bit rates, for each channel.
const BIT_RATES: std::ops::RangeInclusive<u32> = 8_000..=500_000;

/// How many bits a [`VorbisEncoder`] spends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VorbisRate {
    /// The same quality throughout, from -1.0 to 10.0.
    Quality(f32),
    /// So many bits per second on average, for all channels together.
    Average(u32),
}

/// What a [`VorbisEncoder`] is asked to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VorbisSettings {
    /// One of [`SAMPLE_RATES`].
    pub sample_rate: u32,
    /// The channels of the samples: one that [`has_layout`] is true for.
    pub layout: ChannelLayout,
    pub rate: VorbisRate,
}

/// One block of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VorbisPacket {
    pub data: Vec<u8>,
    /// How many samples of each channel [`VorbisDecoder`](super::VorbisDecoder)
    /// gives for it.
    pub samples: u32,
}

/// Whether Vorbis has a layout. Its streams only say how many channels there
/// are, and there is one layout for each number (section 4.3.9). A surround pair
/// may be at the back or at the sides.
pub fn has_layout(layout: ChannelLayout) -> bool {
    let usual = ChannelLayout::for_channels(layout.speakers().len() as u16);
    usual == Some(layout) || layout == ChannelLayout::Surround51Side
}

/// The channels of `layout` in the order of a stream.
fn coded_order(layout: ChannelLayout) -> Vec<usize> {
    use Speaker::*;
    let speakers = layout.speakers();
    let front = [FrontLeft, FrontCentre, FrontRight];
    let rest: &[Speaker] = if speakers.len() > 6 {
        &[SideLeft, SideRight, BackCentre, BackLeft, BackRight, LowFrequency]
    } else {
        &[BackLeft, SideLeft, BackRight, SideRight, LowFrequency]
    };
    front.iter().chain(rest).filter_map(|speaker| speakers.iter().position(|s| s == speaker)).collect()
}

/// The pairs and single channels of a stream, and which of the coders for the
/// two each gets. Stereo has only the first of them, mono the second.
fn tracks(speakers: &[Speaker]) -> Vec<Track> {
    use Speaker::*;
    let find = |speaker: Speaker| speakers.iter().position(|&s| s == speaker);
    let single_coder = usize::from(speakers.len() > 2);
    let mut tracks = Vec::new();
    for (channel, &speaker) in speakers.iter().enumerate() {
        let partner = match speaker {
            FrontLeft => find(FrontRight),
            BackLeft => find(BackRight),
            SideLeft => find(SideRight),
            FrontRight | BackRight | SideRight => continue,
            _ => None,
        };
        match partner {
            Some(partner) => tracks.push(Track::new(vec![channel, partner], 0)),
            None => tracks.push(Track::new(vec![channel], single_coder)),
        }
    }
    tracks
}

/// Encodes interleaved samples as Vorbis packets.
///
/// Packets come out some time after their samples go in, since a block's window
/// depends on the next one. The same samples give the same packets however they
/// are cut into calls.
pub struct VorbisEncoder {
    /// The place of each coded channel among the samples given.
    order: Vec<usize>,
    headers: [Vec<u8>; 3],
    sizes: Sizes,
    set: Set,
    points: [Points; 2],
    tools: Tools,
    analysis: Analysis,
    plan: Plan,
    rate: RateControl,
    tracks: Vec<Track>,
    /// Samples by coded channel. The first ones are number `start` of the sound,
    /// from [`BEFORE`] the middle of the next block on.
    input: Vec<Vec<f32>>,
    start: i64,
    /// The next block: its middle and its size, and the size of the one before
    /// it.
    middle: i64,
    long: bool,
    last_long: bool,
    /// Samples per channel given so far, and those in packets behind the first
    /// one.
    given: u64,
    made: u64,
    finished: bool,
}

impl VorbisEncoder {
    /// Fails for a sample rate, layout or bit rate that there is none of.
    pub fn new(settings: VorbisSettings) -> Result<Self, Error> {
        let VorbisSettings { sample_rate, layout, rate } = settings;
        if !SAMPLE_RATES.contains(&sample_rate) {
            let (least, most) = (SAMPLE_RATES.start(), SAMPLE_RATES.end());
            return Err(Error::Spec(format!("the Vorbis encoder has no sample rate of {sample_rate} Hz, only {least} to {most}")));
        }
        if !has_layout(layout) {
            return Err(Error::Spec(format!("Vorbis has no layout for {} sound", layout.name())));
        }
        let order = coded_order(layout);
        let channels = order.len();
        match rate {
            VorbisRate::Quality(quality) if !(-1.0..=10.0).contains(&quality) => {
                return Err(Error::Spec(format!("a Vorbis quality of {quality} is outside -1 to 10")));
            }
            VorbisRate::Average(rate) if !BIT_RATES.contains(&(rate / channels as u32)) => {
                let limits = [BIT_RATES.start(), BIT_RATES.end()].map(|limit| limit * channels as u32 / 1000);
                return Err(Error::Spec(format!(
                    "{rate} bit/s is outside the {} to {} kbit/s that Vorbis takes for {} sound",
                    limits[0],
                    limits[1],
                    layout.name()
                )));
            }
            _ => {}
        }
        let speakers: Vec<Speaker> = order.iter().map(|&c| layout.speakers()[c]).collect();
        let tracks = tracks(&speakers);
        let any_of = |channels: usize| tracks.iter().any(|track| track.channels.len() == channels);
        let set = Set::new(any_of(2), any_of(1));
        let sizes = Sizes::new(sample_rate);
        let points = [false, true].map(|long| Points::new(sample_rate, long, sizes.of(long) / 2, &set.floor));
        let setup = headers::Setup { classes: &set.floor, points: &points, coders: &set.coders, tracks: &tracks, channels, sizes }.write();
        let usual_rate = if let VorbisRate::Average(rate) = rate { rate } else { 0 };
        Ok(VorbisEncoder {
            headers: [headers::identification(channels, sample_rate, usual_rate, sizes), headers::comments(), setup],
            tools: Tools::new(sample_rate, sizes),
            analysis: Analysis::new(sizes),
            plan: Plan::new(sizes, channels),
            rate: RateControl::new(&settings, channels),
            input: vec![vec![0.0; BEFORE]; channels],
            start: -(BEFORE as i64),
            middle: 0,
            long: false,
            last_long: false,
            given: 0,
            made: 0,
            finished: false,
            order,
            sizes,
            set,
            points,
            tracks,
        })
    }

    /// The three header packets: the first of an Ogg stream, or joined by
    /// [`join_headers`](super::join_headers) what Matroska and WebM want.
    pub fn headers(&self) -> [&[u8]; 3] {
        [&self.headers[0], &self.headers[1], &self.headers[2]]
    }

    /// Samples per channel to drop at the start of the decoded sound: all that
    /// the first packet stands for.
    pub fn delay(&self) -> u32 {
        self.sizes.of(false) as u32 / 2
    }

    /// Samples per channel to drop at the end of the decoded sound. Final after
    /// [`finish`](Self::finish).
    pub fn padding(&self) -> u32 {
        self.made.saturating_sub(self.given) as u32
    }

    /// Take interleaved samples, any number for all channels, with ±1.0 as full
    /// scale. Gives the packets that are complete, often none.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<VorbisPacket>, Error> {
        if self.finished {
            return Err(Error::Encode("the Vorbis encoder is finished and takes no more samples".into()));
        }
        let channels = self.input.len();
        if !samples.len().is_multiple_of(channels) {
            return Err(Error::Encode(format!("{} samples can't be shared out to {channels} channels", samples.len())));
        }
        if let Some(at) = samples.iter().position(|x| !x.is_finite()) {
            return Err(Error::Encode(format!("sample {at} of the block is {}, not a number that can be encoded", samples[at])));
        }
        for (&c, channel) in self.order.iter().zip(&mut self.input) {
            // Louder samples than this would leave the range of the ear model.
            channel.extend(samples.chunks_exact(channels).map(|frame| frame[c].clamp(-256.0, 256.0)));
        }
        let before = self.given;
        self.given += (samples.len() / channels) as u64;
        if before < BEFORE as u64 && self.given >= BEFORE as u64 {
            self.mirror_start();
        }
        let mut packets = Vec::new();
        if self.given >= BEFORE as u64 {
            self.encode_all(&mut packets);
        }
        Ok(packets)
    }

    /// The rest of the packets. The decoded sound of all of them is as long as
    /// what was given, with [`delay`](Self::delay) samples before it and
    /// [`padding`](Self::padding) behind it.
    pub fn finish(&mut self) -> Result<Vec<VorbisPacket>, Error> {
        let mut packets = Vec::new();
        if self.finished {
            return Ok(packets);
        }
        self.finished = true;
        if self.given == 0 {
            return Ok(packets);
        }
        if self.given < BEFORE as u64 {
            self.mirror_start();
        }
        // The sound goes on as its mirror image, so that it doesn't end with a
        // jump, for as long as the last block may reach.
        for channel in &mut self.input {
            let end = channel.len();
            let mirrored = LONGEST.min(self.given as usize);
            channel.extend_from_within(end - mirrored..);
            channel[end..].reverse();
            channel.resize(end + 2 * LONGEST + AHEAD, 0.0);
        }
        self.encode_all(&mut packets);
        Ok(packets)
    }

    /// Put a mirror image before the sound too.
    fn mirror_start(&mut self) {
        for channel in &mut self.input {
            let (before, after) = channel.split_at_mut(BEFORE);
            for (before, after) in before.iter_mut().rev().zip(after) {
                *before = *after;
            }
        }
    }

    /// Encode every block whose samples are there, or at the end all until the
    /// sound is complete.
    fn encode_all(&mut self, packets: &mut Vec<VorbisPacket>) {
        let known = self.start + self.input[0].len() as i64;
        while self.middle + AHEAD.max(AFTER) as i64 <= known && !(self.finished && self.middle > 0 && self.made >= self.given) {
            self.plan.follow(&self.input, self.start, self.middle);
            let next = self.plan.next(self.middle, self.long);
            let data = self.encode_block(next);
            let samples = self.sizes.distance(self.last_long, self.long);
            // The first packet only prepares for the second.
            self.made += if self.middle == 0 { 0 } else { samples as u64 };
            self.rate.spend(8 * data.len(), samples);
            packets.push(VorbisPacket { data, samples: samples as u32 });
            self.middle += self.sizes.distance(self.long, next) as i64;
            self.last_long = self.long;
            self.long = next;
        }
        let done = ((self.middle - BEFORE as i64 - self.start).max(0) as usize).min(self.input[0].len());
        for channel in &mut self.input {
            channel.drain(..done);
        }
        self.start += done as i64;
    }

    /// The packet of the next block, after which comes a long one or not.
    fn encode_block(&mut self, next: bool) -> Vec<u8> {
        let long = self.long;
        let block = Block {
            long,
            slopes: [long && self.last_long, long && next],
            middle: self.middle,
            at: (self.middle - self.start) as usize,
            lines: self.sizes.of(long) / 2,
            price: self.rate.price(),
            tools: &self.tools,
            drawer: Drawer { points: &self.points[usize::from(long)], classes: &self.set.floor },
        };
        for track in &mut self.tracks {
            track.prepare(&self.input, &block, &mut self.analysis, &self.set.coders[track.coder]);
        }

        // Section 4.3.1: a sound packet, its mode, and for long blocks what the
        // neighbours are.
        let mut out = BitWriter::default();
        out.flag(false);
        out.flag(long);
        if long {
            out.flag(block.slopes[0]);
            out.flag(block.slopes[1]);
        }
        for channel in 0..self.input.len() {
            for track in &self.tracks {
                let Some(n) = track.channels.iter().position(|&c| c == channel) else { continue };
                out.flag(track.floors.is_some());
                if let Some(floors) = &track.floors {
                    block.drawer.write(&floors[n], &mut out);
                }
            }
        }
        for track in self.tracks.iter().filter(|track| track.floors.is_some()) {
            self.set.coders[track.coder].write(&track.sent, long, &mut out);
        }
        out.finish()
    }
}
