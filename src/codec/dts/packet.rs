//! What a packet says about its sound, without decoding it.

use super::header::{CoreExtension, CoreHeader};
use super::speakers::{arranged, name};
use super::substream::{self, Part, Substream};
use super::words::WordFormat;
use crate::audio::Speaker;

/// Speakers by the bits of the mask that says which channels an asset has
/// (table 7-10), first of each pair the left one. The crate has no name for
/// those above the listener.
const SPEAKERS: [&[Option<Speaker>]; 16] = [
    &[Some(Speaker::FrontCentre)],
    &[Some(Speaker::FrontLeft), Some(Speaker::FrontRight)],
    &[Some(Speaker::SideLeft), Some(Speaker::SideRight)],
    &[Some(Speaker::LowFrequency)],
    &[Some(Speaker::BackCentre)],
    &[None, None],
    &[Some(Speaker::BackLeft), Some(Speaker::BackRight)],
    &[None],
    &[None],
    &[Some(Speaker::FrontLeftOfCentre), Some(Speaker::FrontRightOfCentre)],
    &[None, None],
    &[Some(Speaker::SideLeft), Some(Speaker::SideRight)],
    &[None],
    &[None, None],
    &[None],
    &[None, None],
];

/// Bits of pairs in that mask.
const SURROUND: usize = 2;
const BACK: usize = 6;
const WIDE: usize = 10;
const SIDE: usize = 11;

/// Which kind of DTS a packet has, by the names that its owner sells them
/// under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Nothing but a core.
    Core,
    /// A core and a sixth channel behind the listener: "DTS-ES".
    ExtraSurround,
    /// A core and what makes it 96 kHz: "DTS 96/24".
    HighRate,
    /// A core, or none, with extensions in a second part: "DTS-HD High
    /// Resolution Audio".
    HighResolution,
    /// Lossless: "DTS-HD Master Audio".
    Lossless,
    /// For low bit rates: "DTS Express".
    Express,
}

/// The speakers of an arrangement.
fn named(arrangement: u8) -> Option<Vec<Speaker>> {
    Some(arranged(arrangement)?.iter().filter_map(|&speaker| name(speaker)).collect())
}

/// What a packet holds, from its headers alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PacketInfo {
    pub profile: Profile,
    /// Of the sound that a decoder gives, as is what follows.
    pub sample_rate: u32,
    /// Of each channel.
    pub samples: u32,
    /// Those that [`DtsDecoder`](super::DtsDecoder) has sound for, in the
    /// order of the bits in a WAV speaker mask.
    pub speakers: Vec<Speaker>,
    /// Bits of each sample of the source.
    pub bits: u8,
    /// The core's own header, if there is a core outside of the extension
    /// substream.
    pub core: Option<CoreHeader>,
}

/// The parts of a packet: its core with the header, and what is behind it.
pub(super) struct Parts<'a> {
    pub(super) core: Option<(CoreHeader, &'a [u8])>,
    pub(super) substream: Option<(Substream, &'a [u8])>,
    /// There is one, but its header is damaged.
    pub(super) is_broken: bool,
}

/// Takes a packet apart, whose bytes are in order. Only the first extension
/// substream counts.
pub(super) fn split(packet: &[u8]) -> Parts<'_> {
    let core = CoreHeader::parse(packet);
    let length = core.as_ref().map_or(0, |core| core.length);
    let core = core.map(|core| {
        let length = core.length.min(packet.len());
        (core, &packet[..length])
    });
    // It starts at a multiple of four bytes. Some files leave the bytes out
    // that are needed for that.
    let places = [length.next_multiple_of(4), length];
    let substream = places.into_iter().find_map(|start| {
        let data = packet.get(start..)?;
        Substream::parse(data).map(|header| {
            let length = header.length.min(data.len());
            (header, &data[..length])
        })
    });
    let sync_word = substream::SYNC_WORD.to_be_bytes();
    let is_there = |start: usize| packet.get(start..).is_some_and(|data| data.starts_with(&sync_word));
    let is_broken = substream.is_none() && places.into_iter().any(is_there);
    Parts { core, substream, is_broken }
}

impl PacketInfo {
    /// `None` if `packet` does not start with a frame.
    pub fn read(packet: &[u8]) -> Option<PacketInfo> {
        if let Some(format) = WordFormat::detect(packet).filter(|&f| f != WordFormat::Big16) {
            return PacketInfo::read(&format.unpack(packet));
        }
        let Parts { core, substream, .. } = split(packet);
        let core = core.map(|(core, _)| core);
        let asset = substream.as_ref().and_then(|(header, _)| header.assets.first());
        let has = |part| asset.is_some_and(|asset| asset.part(part).is_some());
        let mut sample_rate = core.as_ref().map_or(0, |core| core.sample_rate);
        let mut samples = core.as_ref().map_or(0, |core| core.samples);
        let mut bits = core.as_ref().map_or(24, |core| core.source_bits);
        let extension = core.as_ref().and_then(|core| core.extension);
        let mut speakers = match &core {
            Some(core) => {
                let mut speakers = named(core.arrangement)?;
                speakers.extend((core.lfe_spread > 0).then_some(Speaker::LowFrequency));
                speakers.extend(
                    (extension == Some(CoreExtension::BackCentre)).then_some(Speaker::BackCentre),
                );
                speakers
            }
            None => Vec::new(),
        };
        let mut factor = if extension == Some(CoreExtension::HighRate) { 2 } else { 1 };
        if let Some(fixed) = asset.and_then(|asset| asset.fixed) {
            // Those far to the left and right are what 7.1 has at the sides, and
            // the first surround ones are at the back then.
            let is_wide = fixed.speakers >> WIDE & 1 == 1;
            let moved = |bit| match bit {
                SURROUND if is_wide => BACK,
                WIDE => SIDE,
                other => other,
            };
            let all = (0..16).filter(|bit| fixed.speakers >> bit & 1 == 1).map(moved);
            let said: Vec<Speaker> =
                all.flat_map(|bit| SPEAKERS[bit]).filter_map(|&speaker| speaker).collect();
            if said.len() >= speakers.len() {
                speakers = said;
            }
            if speakers.is_empty() {
                speakers = named(if fixed.channels == 1 { 0 } else { 2 })?;
            }
            if core.is_none() {
                let (duration, clock) = substream.as_ref()?.0.duration?;
                sample_rate = fixed.sample_rate;
                samples = (u64::from(duration) * u64::from(sample_rate) / u64::from(clock)) as u32;
                factor = 1;
            } else if has(Part::Lossless) || has(Part::HighRate) {
                factor = (fixed.sample_rate / sample_rate).max(1);
            }
            bits = fixed.bits.max(bits);
        }
        speakers.sort_unstable_by_key(|&speaker| speaker as u32);
        speakers.dedup();
        let profile = if has(Part::Lossless) {
            Profile::Lossless
        } else if has(Part::Express) {
            Profile::Express
        } else if asset.is_some() {
            Profile::HighResolution
        } else {
            match extension {
                Some(CoreExtension::BackCentre | CoreExtension::MoreChannels) => Profile::ExtraSurround,
                Some(CoreExtension::HighRate) => Profile::HighRate,
                None => Profile::Core,
            }
        };
        (sample_rate > 0 && samples > 0).then_some(PacketInfo {
            profile,
            sample_rate: sample_rate * factor,
            samples: samples * factor,
            speakers,
            bits,
            core,
        })
    }

    /// How many channels a decoder gives.
    pub fn channels(&self) -> u8 {
        self.speakers.len() as u8
    }
}

/// How long a packet is in bytes, by its headers, and whether that is certain.
/// `None` if `data` does not start with one.
pub(super) fn length(data: &[u8]) -> Option<usize> {
    let mut end = 0;
    if let Some(format) = WordFormat::detect(data) {
        let head = &data[..data.len().min(40)];
        end = format.stored(CoreHeader::parse(&format.unpack(head))?.length);
        if format != WordFormat::Big16 {
            return Some(end);
        }
    }
    let mut indices = 0;
    loop {
        let next = [end.next_multiple_of(4), end].into_iter().find_map(|start| {
            let data = data.get(start..)?;
            let (_, length) = substream::sizes(data)?;
            // Each one has a higher number than the one before.
            let index = data[5] >> 6;
            (substream::is_intact(data) && (index >= indices)).then_some((start + length, index))
        });
        let Some((next, index)) = next else { break };
        end = next;
        indices = index + 1;
    }
    (end > 0).then_some(end)
}
