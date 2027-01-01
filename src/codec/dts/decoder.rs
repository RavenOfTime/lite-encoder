//! From packets to samples.

use super::channels::{clip, Bands, Damage, Group, Manner, HISTORY};
use super::core::Core;
use super::fixed;
use super::header::{CoreExtension, CoreHeader};
use super::high::{self, High};
use super::joining::join;
use super::lfe;
use super::lossless::Frame;
use super::master::{core_speaker, Master, Sound};
use super::more::{self, More};
use super::packet::{split, Parts};
use super::residual;
use super::speakers::{self, Mask};
use super::substream::{Part, Substream};
use super::synthesis::{Filter, Synthesis, FOR_32, FOR_64};
use super::words::WordFormat;
use crate::codec::ac3::AudioBlock;
use crate::Error;

/// What a sample of 24 bits is divided by.
const FULL_SCALE: f32 = 8_388_608.0;

/// Channels that a core can have, without the one for low frequencies.
const CORE_CHANNELS: usize = 5;

/// A decoder for DTS.
pub struct DtsDecoder {
    core: Core,
    /// Sets of channels that come on top of those.
    more: Vec<Group>,
    /// How the channels were laid out in the last frame that had them all.
    layout: Layout,
    /// More bands for all of them, for twice the sampling rate.
    high: High,
    is_high: bool,
    /// By channel of the stream: [`CORE_CHANNELS`] for the core, and then
    /// those of the other sets.
    filters: Vec<Synthesis<32>>,
    high_filters: Vec<Synthesis<64>>,
    low_doubler: lfe::Doubler<f32>,
    exact_filters: Vec<fixed::Synthesis<32>>,
    exact_high_filters: Vec<fixed::Synthesis<64>>,
    exact_low_doubler: lfe::Doubler<i32>,
    master: Master,
    /// What the lossless frames are like, as long as there are some.
    lossless: Option<Lossless>,
    /// Whether each channel of the substream is for one speaker, by the last
    /// frame that said so.
    is_plain: bool,
    is_exact: bool,
    damaged: u64,
}

/// What an extension says about the speakers.
#[derive(Default)]
struct Layout {
    /// Those of the core, as a mask, if they are not the usual ones.
    core: Option<u32>,
    /// The bits of the others.
    added: Vec<u32>,
}

/// What is known of lossless sound before its frames are decoded.
#[derive(Debug, Clone, Default)]
struct Lossless {
    sample_rate: u32,
    /// The bits of all speakers, once there was a frame.
    speakers: Vec<u32>,
}

/// What a packet has below lossless sound.
struct Base {
    header: CoreHeader,
    /// The bits of the speakers of the core's own channels.
    speakers: Vec<u32>,
    more: More,
    /// The bits of speakers whose data is damaged.
    silent: Vec<u32>,
}

/// Sound as it is in the stream: each channel with the bit of its speaker.
type Planes<T> = Vec<(u32, Vec<T>)>;

impl Default for DtsDecoder {
    fn default() -> Self {
        Self::new()
    }
}

fn damaged(what: Damage) -> Error {
    Error::Decode(format!("DTS: {what}"))
}

impl DtsDecoder {
    pub fn new() -> Self {
        DtsDecoder {
            core: Core::new(),
            more: Vec::new(),
            layout: Layout::default(),
            high: High::new(),
            is_high: false,
            filters: Vec::new(),
            high_filters: Vec::new(),
            low_doubler: lfe::Doubler::default(),
            exact_filters: Vec::new(),
            exact_high_filters: Vec::new(),
            exact_low_doubler: lfe::Doubler::default(),
            master: Master::default(),
            lossless: None,
            is_plain: true,
            is_exact: false,
            damaged: 0,
        }
    }

    /// Whether to calculate in integers, as lossless sound needs it. All
    /// samples are then whole numbers of 24 bits, and the same as those of
    /// other decoders to the last bit. Otherwise it is faster, and nothing is
    /// rounded.
    pub fn set_exact(&mut self, is_exact: bool) {
        self.is_exact = is_exact;
    }

    /// Forgets the sound before, as after a jump to another place.
    pub fn reset(&mut self) {
        self.core.forget();
        self.more.iter_mut().for_each(Group::forget);
        self.filters.iter_mut().for_each(Synthesis::forget);
        self.high.forget();
        self.high_filters.iter_mut().for_each(Synthesis::forget);
        self.low_doubler = lfe::Doubler::default();
        self.exact_filters.iter_mut().for_each(fixed::Synthesis::forget);
        self.exact_high_filters.iter_mut().for_each(fixed::Synthesis::forget);
        self.exact_low_doubler = lfe::Doubler::default();
        self.master.forget();
    }

    /// Frames that were damaged, and so are silent or miss something.
    pub fn damaged_frames(&self) -> u64 {
        self.damaged
    }

    /// Decodes a packet: one core frame, with what belongs to it.
    ///
    /// Gains for the dynamic range and for dialogue are left alone. A packet
    /// that is damaged is an error, and the next one is decoded as if this one
    /// had been silent.
    pub fn decode(&mut self, packet: &[u8]) -> Result<AudioBlock, Error> {
        let result = match WordFormat::detect(packet) {
            Some(format) => self.decode_packet(&format.unpack(packet)),
            None => self.decode_packet(packet),
        };
        result.map_err(|damage| {
            self.damaged += 1;
            self.reset();
            damaged(damage)
        })
    }

    fn decode_packet(&mut self, packet: &[u8]) -> Result<AudioBlock, Damage> {
        let Parts { core, substream, is_broken } = split(packet);
        let substream = substream.as_ref();
        let base = match core {
            Some((header, data)) => Some(self.read_base(header, data, substream, is_broken)?),
            None => None,
        };
        let frame = match self.next_lossless(substream, is_broken) {
            Err(damage) if base.is_none() => return Err(damage),
            Err(_) => {
                self.damaged += 1;
                None
            }
            Ok(frame) => frame,
        };
        let Some(lossless) = self.lossless.clone() else {
            let base = base.ok_or("the packet has nothing that can be decoded")?;
            return Ok(self.lossy(&base));
        };
        // Even if no frame needs the core, the next one can, and the filters
        // look back.
        let mut core = Vec::new();
        if let Some(base) = &base {
            core = self.integers(base, lossless.sample_rate > base.header.sample_rate);
        }
        let sound = match frame {
            Some((data, frame)) => self.master.read(&data, &frame, &core).map(Some),
            None => Ok(None),
        };
        let sound = match sound {
            Err(damage) if base.is_none() => return Err(damage),
            Err(_) => {
                self.damaged += 1;
                None
            }
            Ok(sound) => sound,
        };
        let base = base.as_ref();
        let (planes, sample_rate) = match (sound, base) {
            (Some(sound), _) => {
                let speakers = sound.planes.iter().map(|&(speaker, _)| speaker).collect();
                let Sound { planes, sample_rate } = sound;
                self.lossless = Some(Lossless { sample_rate, speakers });
                (planes, sample_rate)
            }
            // The core takes its place, with as many samples.
            (None, Some(base)) => {
                unmix_integers(&mut core, &base.more);
                let mut sample_rate = base.header.sample_rate;
                if lossless.sample_rate > sample_rate {
                    sample_rate *= 2;
                }
                if lossless.sample_rate > sample_rate {
                    // Lossless sound has a second band here, which is silent.
                    sample_rate *= 2;
                    for (_, plane) in &mut core {
                        let empty = vec![0; plane.len()];
                        *plane = join(std::mem::take(plane), empty, &Default::default());
                    }
                }
                let samples = core.first().map_or(0, |(_, plane)| plane.len());
                for speaker in lossless.speakers {
                    let has = |wanted| core.iter().any(|&(speaker, _)| speaker == wanted);
                    if !has(speaker) && !has(core_speaker(speaker)) {
                        core.push((speaker, vec![0; samples]));
                    }
                }
                (core, sample_rate)
            }
            (None, None) => return Err("lossless sound starts in the middle of a frame"),
        };
        let (speakers, planes) = speakers::sorted(to_floats(planes));
        Ok(AudioBlock { speakers, planes, sample_rate })
    }

    /// Reads the core and everything that adds to it, but for lossless sound.
    fn read_base(
        &mut self,
        header: CoreHeader,
        data: &[u8],
        substream: Option<&(Substream, &[u8])>,
        is_broken: bool,
    ) -> Result<Base, Damage> {
        let speakers = speakers::arranged(header.arrangement)
            .ok_or("the arrangement of the channels is not one of the standard's")?;
        self.core.read(&header, data)?;
        let more = if is_broken {
            Err("the substream is damaged")
        } else {
            self.read_more(&header, data, substream)
        };
        // The core is there without it. The other speakers are silent then.
        let mut silent = Vec::new();
        let more = match more {
            Ok(more) => {
                let added = more.sets.iter().flatten().map(|added| added.speaker).collect();
                self.layout = Layout { core: more.core_speakers, added };
                more
            }
            Err(_) => {
                self.damaged += 1;
                silent.clone_from(&self.layout.added);
                More { core_speakers: self.layout.core, ..More::default() }
            }
        };
        if self.add_residual(&header, substream).is_err() {
            self.damaged += 1;
        }
        // The bands above those of the core are not what lossless sound was made
        // for, even if they are there. The standard does not say so, but only
        // then the samples come out right.
        let is_below = matches!(part(substream, Part::Lossless), Ok(Some(_)));
        let high = if is_below { Ok(false) } else { self.read_high(&header, data, substream) };
        match high {
            Ok(is_high) => self.is_high = is_high,
            // Without it there is silence in the bands above, if the frames
            // before had some.
            Err(_) => {
                self.damaged += 1;
                self.high.clear();
            }
        }
        let speakers = match more.core_speakers {
            Some(mask) => speakers::renamed(speakers, mask),
            None => speakers.to_vec(),
        };
        Ok(Base { header, speakers, more, silent })
    }

    /// The next lossless frame, if there is lossless sound and the frame is
    /// there in full, with its headers read.
    fn next_lossless(
        &mut self,
        substream: Option<&(Substream, &[u8])>,
        is_broken: bool,
    ) -> Result<Option<(Vec<u8>, Frame)>, Damage> {
        // A damaged header says nothing about what there was.
        if is_broken {
            self.master.forget();
            return Ok(None);
        }
        let asset = substream.and_then(|(substream, _)| substream.assets.first());
        let Some(data) = part(substream, Part::Lossless)? else {
            self.lossless = None;
            return Ok(None);
        };
        let fixed = asset.and_then(|asset| asset.fixed);
        if let Some(fixed) = fixed {
            self.is_plain = fixed.is_plain;
        }
        if self.lossless.is_none() {
            let sample_rate = fixed.unwrap_or_default().sample_rate;
            self.lossless = Some(Lossless { sample_rate, speakers: Vec::new() });
        }
        let Some(asset) = asset else { return Ok(None) };
        let Some(data) = self.master.take(data, asset.lossless_sync, asset.stream)? else {
            return Ok(None);
        };
        let frame = Frame::read(&data, self.is_plain)?;
        if let Some(lossless) = &mut self.lossless {
            lossless.sample_rate = frame.sets[0].sample_rate;
        }
        Ok(Some((data, frame)))
    }

    /// The sound of a packet without lossless sound.
    fn lossy(&mut self, base: &Base) -> AudioBlock {
        let mut planes = if self.is_exact {
            let mut planes = self.integers(base, self.is_high);
            unmix_integers(&mut planes, &base.more);
            to_floats(planes)
        } else {
            let mut planes = self.floats(base);
            let scaled = |out, scale| out * (scale as f32 / 65536.0);
            unmix(&mut planes, &base.more, scaled, |out, sample, scale, factor| {
                out - scaled(sample, scale) * (factor as f32 / 32768.0)
            });
            planes
        };
        let samples = planes.first().map_or(0, |(_, plane)| plane.len());
        planes.extend(base.silent.iter().map(|&speaker| (speaker, vec![0.0; samples])));
        let (speakers, planes) = speakers::sorted(planes);
        let sample_rate = base.header.sample_rate << u32::from(self.is_high);
        AudioBlock { speakers, planes, sample_rate }
    }

    /// Reads the channels that the core does not have.
    fn read_more(
        &mut self,
        header: &CoreHeader,
        frame: &[u8],
        substream: Option<&(Substream, &[u8])>,
    ) -> Result<More, Damage> {
        self.more.iter_mut().for_each(|group| group.codings.clear());
        if let Some(data) = part(substream, Part::MoreChannels)? {
            return more::read_xxch(data, header, &self.core, &mut self.more);
        }
        match header.extension {
            Some(CoreExtension::BackCentre) => match more::find(frame, self.core.end, more::starts_xch) {
                Some(data) => more::read_xch(data, header, &self.core, &mut self.more),
                None => Err("the extension for one more channel is missing"),
            },
            Some(CoreExtension::MoreChannels) => match more::find(frame, self.core.end, more::starts_xxch) {
                Some(data) => more::read_xxch(data, header, &self.core, &mut self.more),
                None => Err("the extension for more channels is missing"),
            },
            _ => Ok(More::default()),
        }
    }

    /// Adds what the core and the channels on top of it leave out.
    fn add_residual(
        &mut self,
        header: &CoreHeader,
        substream: Option<&(Substream, &[u8])>,
    ) -> Result<(), Damage> {
        let Some(data) = part(substream, Part::Residual)? else { return Ok(()) };
        let groups = std::iter::once(&mut self.core.group).chain(&mut self.more);
        residual::add(data, groups, &self.core.spans, Manner::of(header))
    }

    /// Reads what makes the sampling rate twice that of the core, and says
    /// whether there is something like that.
    fn read_high(
        &mut self,
        header: &CoreHeader,
        frame: &[u8],
        substream: Option<&(Substream, &[u8])>,
    ) -> Result<bool, Damage> {
        let (data, core_channels) = match part(substream, Part::HighRate)? {
            Some(data) => (data, None),
            None if header.extension == Some(CoreExtension::HighRate) => {
                let data = more::find(frame, self.core.end, high::starts);
                let data = data.ok_or("the extension to twice the rate is missing")?;
                (data, Some(self.core.group.codings.len()))
            }
            None => return Ok(false),
        };
        let manner = Manner::of(header);
        self.high.read(data, core_channels, &self.core.spans, manner, header.keeps_history)?;
        Ok(true)
    }

    /// The bands of all channels there are, with the numbers of their filters
    /// and the bits of their speakers.
    fn bands<'a>(&'a self, base: &Base) -> Vec<(usize, u32, &'a Bands)> {
        let core = self.core.group.active().iter().zip(&base.speakers).enumerate();
        let core = core.map(|(index, (bands, &speaker))| (index, speaker, bands));
        let sets = base.more.sets.iter().zip(&self.more);
        let added = sets.flat_map(|(set, group)| set.iter().zip(group.active())).enumerate();
        core.chain(added.map(|(index, (added, bands))| (CORE_CHANNELS + index, added.speaker, bands)))
            .collect()
    }

    /// The sound of all channels there are.
    fn floats(&mut self, base: &Base) -> Planes<f32> {
        let header = &base.header;
        let mut planes = if self.is_high {
            self.high_floats(base)
        } else {
            let mut filters = std::mem::take(&mut self.filters);
            let filter = if header.is_exact_filter { Filter::Exact } else { Filter::Smooth };
            let planes = self.bands(base).into_iter().map(|(index, speaker, bands)| {
                let mut plane = vec![0.0; header.samples as usize];
                for (part, out) in plane.chunks_mut(256).enumerate() {
                    let start = HISTORY + 8 * part;
                    let lanes = std::array::from_fn(|band| {
                        std::array::from_fn(|t| bands.samples[band][start + t] as f32)
                    });
                    at(&mut filters, index, Synthesis::new).run(&FOR_32, &lanes, filter, out);
                }
                (speaker, plane)
            });
            let planes = planes.collect();
            self.filters = filters;
            planes
        };
        for left in header.sums() {
            if let Some([(_, left), (_, right)]) = planes[left..].first_chunk_mut() {
                for (left, right) in left.iter_mut().zip(right) {
                    (*left, *right) = (*left + *right, *left - *right);
                }
            }
        }
        if header.lfe_spread > 0 {
            let mut low = lfe::interpolate(&self.core.low, header.lfe_spread);
            if self.is_high {
                low = self.low_doubler.run(&low);
            }
            planes.push((Mask::LOW, low));
        }
        planes
    }

    /// The channels at twice the rate of the core, without the one for low
    /// frequencies.
    fn high_floats(&mut self, base: &Base) -> Planes<f32> {
        let mut filters = std::mem::take(&mut self.high_filters);
        let mut high = self.high.active();
        let planes = self.bands(base).into_iter().map(|(index, speaker, bands)| {
            let high = high.next();
            let mut plane = vec![0.0; 2 * base.header.samples as usize];
            for (part, out) in plane.chunks_mut(512).enumerate() {
                let start = HISTORY + 8 * part;
                let lanes = std::array::from_fn(|band| {
                    std::array::from_fn(|t| {
                        let core = bands.samples.get(band).map_or(0, |samples| samples[start + t]);
                        (core + high.map_or(0, |high| high.samples[band][start + t])) as f32
                    })
                });
                let filter = at(&mut filters, index, Synthesis::new);
                filter.run(&FOR_64, &lanes, Filter::Smooth, out);
            }
            (speaker, plane)
        });
        let planes = planes.collect();
        self.high_filters = filters;
        planes
    }

    /// The same in whole numbers of 24 bits, at twice the rate of the core if
    /// `is_double`.
    fn integers(&mut self, base: &Base, is_double: bool) -> Planes<i32> {
        let header = &base.header;
        let filter = if header.is_exact_filter { Filter::Exact } else { Filter::Smooth };
        let slots = header.samples as usize / 32;
        let mut planes: Planes<i32>;
        if is_double {
            let mut filters = std::mem::take(&mut self.exact_high_filters);
            let mut high = self.is_high.then(|| self.high.active()).into_iter().flatten();
            let bands = self.bands(base).into_iter();
            planes = bands.map(|(index, speaker, bands)| {
                let high = high.next();
                let synthesis = at(&mut filters, index, fixed::Synthesis::new);
                let mut plane = vec![0; 64 * slots];
                for (slot, out) in plane.as_chunks_mut().0.iter_mut().enumerate() {
                    let numbers = std::array::from_fn(|band| {
                        let core = bands.samples.get(band).map_or(0, |samples| samples[HISTORY + slot]);
                        core + high.map_or(0, |high| high.samples[band][HISTORY + slot])
                    });
                    synthesis.run(&fixed::FOR_64, &numbers, Filter::Smooth, out);
                }
                (speaker, plane)
            }).collect();
            self.exact_high_filters = filters;
        } else {
            let mut filters = std::mem::take(&mut self.exact_filters);
            let bands = self.bands(base).into_iter();
            planes = bands.map(|(index, speaker, bands)| {
                let synthesis = at(&mut filters, index, fixed::Synthesis::new);
                let mut plane = vec![0; 32 * slots];
                for (slot, out) in plane.as_chunks_mut().0.iter_mut().enumerate() {
                    let numbers = std::array::from_fn(|band| bands.samples[band][HISTORY + slot]);
                    synthesis.run(&fixed::FOR_32, &numbers, filter, out);
                }
                (speaker, plane)
            }).collect();
            self.exact_filters = filters;
        }
        for left in header.sums() {
            if let Some([(_, left), (_, right)]) = planes[left..].first_chunk_mut() {
                for (left, right) in left.iter_mut().zip(right) {
                    let (sum, difference) = (*left + *right, *left - *right);
                    (*left, *right) = (clip(sum.into()), clip(difference.into()));
                }
            }
        }
        if header.lfe_spread > 0 {
            let mut low = match header.lfe_spread {
                64 => lfe::interpolate_fixed(&self.core.low),
                // Nobody has whole numbers for this one.
                spread => lfe::interpolate(&self.core.low, spread).into_iter().map(to_integer).collect(),
            };
            if is_double {
                low = self.exact_low_doubler.run(&low);
            }
            planes.push((Mask::LOW, low));
        }
        planes
    }
}

/// The data of a kind of extension in the first asset of a substream.
fn part<'a>(
    substream: Option<&(Substream, &'a [u8])>,
    kind: Part,
) -> Result<Option<&'a [u8]>, Damage> {
    let Some((substream, data)) = substream else { return Ok(None) };
    let place = substream.assets.first().and_then(|asset| asset.part(kind));
    place.map(|place| data.get(place).ok_or("the substream ends early")).transpose()
}

/// The entry at `index`, after new ones have been made up to there.
fn at<T>(all: &mut Vec<T>, index: usize, new: impl FnMut() -> T) -> &mut T {
    if all.len() <= index {
        all.resize_with(index + 1, new);
    }
    &mut all[index]
}

fn to_integer(sample: f32) -> i32 {
    // Too large ones are cut off by this.
    (sample * FULL_SCALE).round() as i32
}

fn to_floats(planes: Planes<i32>) -> Planes<f32> {
    let to_float = |sample: i32| clip(sample.into()) as f32 / FULL_SCALE;
    planes.into_iter().map(|(s, plane)| (s, plane.into_iter().map(to_float).collect())).collect()
}

fn unmix_integers(planes: &mut Planes<i32>, more: &More) {
    let times = |sample: i32, factor: i32, bits: u32| {
        (i64::from(sample) * i64::from(factor) + (1i64 << (bits - 1))) >> bits
    };
    // Too loud is only what still is so at the end.
    let limit = |sample: i64| sample.clamp(-1 << 30, 1 << 30) as i32;
    let scaled = |out, scale| limit(times(out, scale, 16));
    unmix(planes, more, scaled, |out, sample, scale, factor| {
        limit(i64::from(out) - times(sample, limit(times(scale, factor, 16)), 15))
    });
}

/// Takes channels that have been mixed into others out of them again.
fn unmix<T: Copy>(
    planes: &mut Planes<T>,
    more: &More,
    scaled: impl Fn(T, i32) -> T,
    less: impl Fn(T, T, i32, i32) -> T,
) {
    // The last set was mixed in last, into all before it.
    for (index, (set, &scale)) in more.sets.iter().zip(&more.scales).enumerate().rev() {
        if scale != 1 << 16 {
            let is_later = |speaker| {
                more.sets[index..].iter().flatten().any(|added| added.speaker == speaker)
            };
            for (_, plane) in planes.iter_mut().filter(|plane| !is_later(plane.0)) {
                plane.iter_mut().for_each(|out| *out = scaled(*out, scale));
            }
        }
        for added in set {
            let Some(index) = planes.iter().position(|plane| plane.0 == added.speaker) else {
                continue;
            };
            let from = std::mem::take(&mut planes[index].1);
            for &(speaker, factor) in &added.mixed {
                if let Some((_, plane)) = planes.iter_mut().find(|plane| plane.0 == speaker) {
                    for (out, &sample) in plane.iter_mut().zip(&from) {
                        *out = less(*out, sample, scale, factor);
                    }
                }
            }
            planes[index].1 = from;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::random::{stream, Random};
    use super::super::PacketReader;
    use super::*;
    use crate::audio::Speaker;

    fn decode(stream: &[u8], is_exact: bool) -> Vec<Result<AudioBlock, Error>> {
        let mut decoder = DtsDecoder::new();
        decoder.set_exact(is_exact);
        PacketReader::new(stream).map(|packet| decoder.decode(packet)).collect()
    }

    fn samples(blocks: Vec<Result<AudioBlock, Error>>) -> Vec<f32> {
        blocks.into_iter().flat_map(|block| block.unwrap().planes.concat()).collect()
    }

    /// The largest difference, and the largest sample.
    fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let most = |all: &mut dyn Iterator<Item = f32>| all.fold(0.0, |x: f32, y| x.max(y.abs()));
        (most(&mut a.iter().zip(b).map(|(a, b)| a - b)), most(&mut b.iter().copied()))
    }

    #[test]
    fn both_ways_to_calculate_agree() {
        for lfe in 0..3 {
            // Nothing in these is too loud, which only whole numbers cut off.
            let mut stream = stream(13, 9, lfe, 6);
            let check = |stream: &[u8], tolerance| {
                // The filters for low frequencies at 1/64 of the rate have
                // different shapes.
                let without_low = |is_exact| -> Vec<f32> {
                    let blocks = decode(stream, is_exact).into_iter().map(Result::unwrap);
                    let planes = blocks.flat_map(|block| block.speakers.into_iter().zip(block.planes));
                    planes.filter(|(s, _)| *s != Speaker::LowFrequency).flat_map(|(_, p)| p).collect()
                };
                let (difference, largest) = compare(&without_low(false), &without_low(true));
                assert!(largest > 0.1 && difference < tolerance, "{lfe}: {difference}");
            };
            // They have filters from different editions of the standard for
            // frames that say that the filter is the exact one.
            check(&stream, 1e-3);
            let frames: Vec<usize> = PacketReader::new(&stream).map(<[u8]>::len).collect();
            let mut start = 0;
            for length in frames {
                let has_checksums = stream[start + 4] & 2 > 0;
                stream[start + if has_checksums { 13 } else { 11 }] &= 0x7f;
                start += length;
            }
            check(&stream, 2e-5);
        }
    }

    #[test]
    fn words_can_be_stored_in_other_ways() {
        let stream = stream(3, 2, 0, 4);
        let expected = samples(decode(&stream, false));
        // Two bytes the other way round, and 14 bits in each 16.
        let swapped: Vec<u8> =
            stream.as_chunks::<2>().0.iter().flat_map(|&[a, b]| [b, a]).collect();
        assert_eq!(samples(decode(&swapped, false)), expected);
        for order in [u16::to_be_bytes, u16::to_le_bytes] {
            let mut packed = Vec::new();
            for frame in PacketReader::new(&stream) {
                let bit = |i: usize| frame.get(i / 8).map_or(0, |byte| byte >> (7 - i % 8) & 1);
                for word in 0..(8 * frame.len()).div_ceil(14) {
                    let word = (0..14).fold(0, |all, i| all << 1 | i16::from(bit(14 * word + i)));
                    // The two bits on top repeat the sign.
                    packed.extend(order((word << 2 >> 2) as u16));
                }
            }
            assert_eq!(samples(decode(&packed, false)), expected);
        }
    }

    #[test]
    fn a_damaged_frame_costs_that_frame() {
        let mut stream = stream(4, 9, 2, 8);
        let good = decode(&stream, false);
        let frames: Vec<_> = PacketReader::new(&stream).map(<[u8]>::len).collect();
        // The check word at the end of the fourth frame's last subframe, or in
        // the padding behind it.
        let end: usize = frames[..4].iter().sum();
        stream[end - 8..end].fill(0x55);
        let damaged = decode(&stream, false);
        assert_eq!(damaged.len(), good.len());
        assert!(damaged[3].is_err());
        assert_eq!(damaged.iter().filter(|block| block.is_err()).count(), 1);
        for index in [0, 1, 2] {
            assert_eq!(damaged[index].as_ref().unwrap(), good[index].as_ref().unwrap());
        }
    }

    /// Whatever the bytes are, there is an answer.
    #[test]
    fn damaged_streams_do_no_harm() {
        let random = &mut Random::new(9);
        for arrangement in 0..10 {
            let stream = stream(6, arrangement, 2 * (arrangement % 2), 4);
            for _ in 0..20 {
                let mut stream = stream.clone();
                for _ in 0..1 + random.below(20) {
                    let place = random.below(stream.len() as u32) as usize;
                    stream[place] = random.below(256) as u8;
                }
                let blocks = decode(&stream, random.chance(50));
                assert!(blocks.iter().flatten().all(|block| block.planes.iter().flatten().all(|x| x.is_finite())));
            }
        }
    }
}
