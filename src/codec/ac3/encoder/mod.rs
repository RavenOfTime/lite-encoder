//! An AC-3 encoder of our own, after clause 7 of ETSI TS 102 366 (ATSC A/52).
//! It is the counterpart of [`Ac3Decoder`](super::Ac3Decoder) and shares its
//! tables and its bit allocation.
//!
//! A frame has six blocks of 256 samples and always the same length, so it has
//! to make the best of its bits by itself:
//!
//! 1. [`listen`] finds sudden onsets, whose blocks get short transforms, and
//!    works out with a model of the ear how much noise every band hides.
//! 2. [`transform`] gives the coefficients. Left and right become a sum and a
//!    difference in the bands where that is cheaper, and what is too high to
//!    be worth its bits is left out.
//! 3. [`exponents`] decides how finely the size of the coefficients is sent,
//!    and how often anew.
//! 4. [`search`] shapes the noise as the ear wants it, as far as the format
//!    lets it, and fills the frame.
//! 5. [`frame`] writes it down.

mod coupling;
mod exponents;
mod frame;
mod listen;
mod mantissas;
mod part;
mod rough;
mod search;
mod transform;

use coupling::{Costs, Coupling, Member};
use exponents::Kind;
use frame::{Frame, Length, Stream};
use listen::{mean, Halves, Heard, Listener, Tools, AFTER, BEFORE, VIEWS};
use part::{Part, Twin, APART};
use rough::{bins_of, by_bin, lost, Rough, Sums};
use search::{Allocation, Search};
use transform::{Analysis, Spectra, Spectrum, WINDOW};

use super::allocation::{BANDS, BAND_OF_BIN, BAND_START};
use super::header::{BIT_RATES, BLOCK};
use crate::audio::{ChannelLayout, Speaker};
use crate::avx2::{self, Kernel};
use crate::codec::sound_coding::cost::audible;
use crate::codec::sound_coding::math::sum;
use crate::Error;

/// Audio blocks in a frame.
const BLOCKS: usize = 6;
/// Samples of each channel in a frame.
const FRAME: usize = BLOCKS * BLOCK;
/// Samples the decoder is late by: the first block only has the sound that
/// overlaps with one before it.
const DELAY: usize = BLOCK;

/// The sample rates of AC-3, by `fscod`.
pub const SAMPLE_RATES: [u32; 3] = [48_000, 44_100, 32_000];

/// The bit rates of AC-3 in bits per second.
pub fn bit_rates() -> impl Iterator<Item = u32> {
    BIT_RATES.into_iter().map(|rate| 1000 * rate)
}

/// What an [`Ac3Encoder`] is asked to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ac3Settings {
    /// One of [`SAMPLE_RATES`].
    pub sample_rate: u32,
    /// The channels of the samples: one of those that
    /// [`channel_mode`] knows.
    pub layout: ChannelLayout,
    /// One of [`bit_rates`], for all channels together.
    pub bit_rate: u32,
    /// How far dialogue lies below full scale in dB, from 1 to 31, `dialnorm`.
    /// Receivers make all programmes equally loud by it: at 31 they leave the
    /// sound as it is, at others they make it softer by what is missing.
    pub dialogue_level: u8,
}

/// `acmod`, and whether there is a low frequency channel. `None` if AC-3 has no
/// such layout.
pub fn channel_mode(layout: ChannelLayout) -> Option<(u8, bool)> {
    Some(match layout {
        ChannelLayout::Mono => (1, false),
        ChannelLayout::Stereo => (2, false),
        ChannelLayout::Stereo21 => (2, true),
        ChannelLayout::Surround30 => (3, false),
        ChannelLayout::Surround40 => (5, false),
        ChannelLayout::Quad => (6, false),
        ChannelLayout::Surround50 => (7, false),
        ChannelLayout::Surround51 | ChannelLayout::Surround51Side => (7, true),
        ChannelLayout::Surround61
        | ChannelLayout::Surround71
        | ChannelLayout::Surround71Wide => return None,
    })
}

/// The channels of `layout` in the order of a frame.
fn coded_order(layout: ChannelLayout) -> Vec<usize> {
    use Speaker::*;
    let wanted = [FrontLeft, FrontCentre, FrontRight, BackLeft, SideLeft, BackRight, SideRight, BackCentre, LowFrequency];
    wanted.into_iter().filter_map(|speaker| layout.speakers().iter().position(|&s| s == speaker)).collect()
}

/// The lengths of the frames of a stream.
struct Lengths {
    /// Index of the bit rate.
    index: usize,
    /// Words of a frame, and the remainder over the sample rate.
    words: usize,
    rest: u32,
    sample_rate: u32,
    /// The remainders so far.
    sum: u32,
}

impl Lengths {
    fn new(sample_rate: u32, index: usize) -> Lengths {
        // 1536 samples, in words of 16 bits.
        let scaled = BIT_RATES[index] * 1000 * 96;
        Lengths { index, words: (scaled / sample_rate) as usize, rest: scaled % sample_rate, sample_rate, sum: 0 }
    }

    /// The next one: a word more now and then, where the rate asks for a
    /// fraction of one.
    fn next(&mut self) -> Length {
        self.sum += self.rest;
        let longer = self.sum >= self.sample_rate;
        if longer {
            self.sum -= self.sample_rate;
        }
        Length { code: (2 * self.index) as u8 + u8::from(longer), words: self.words + usize::from(longer) }
    }
}

/// Encodes interleaved samples as AC-3 frames, each of which stands alone.
///
/// Frames come out some time after their samples go in, since the ear model
/// looks ahead. The same samples give the same frames however they are cut into
/// calls.
pub struct Ac3Encoder {
    stream: Stream,
    /// The place of each coded channel among the samples given.
    order: Vec<usize>,
    lengths: Lengths,
    tools: Tools,
    /// One for every two channels.
    listeners: Vec<Listener>,
    /// One for left and right of stereo together, or one for each channel.
    heard: Vec<Heard>,
    analysis: Analysis,
    search: Search,
    /// The channels in the order of a frame, after what they share if they are
    /// coupled.
    parts: Vec<Part>,
    /// The first sub-band that may be coupled. `None` if there are too few
    /// channels for it.
    coupled_from: Option<usize>,
    allocation: Allocation,
    /// Coefficients of the frame by channel, and those of a pair's views.
    spectra: Vec<Spectra>,
    /// How audible noise is in the left and the right channel of a pair, if
    /// they are sent by themselves.
    apart: [[Halves; BLOCKS]; 2],
    /// Samples by coded channel, from [`BEFORE`] the next frame on.
    input: Vec<Vec<f32>>,
    /// Samples per channel given so far, and frames made.
    given: u64,
    made: u64,
    finished: bool,
}

impl Ac3Encoder {
    /// Fails when the format has no such sample rate, layout or bit rate.
    pub fn new(settings: Ac3Settings) -> Result<Self, Error> {
        let Ac3Settings { sample_rate, layout, bit_rate, dialogue_level } = settings;
        let rate_code = SAMPLE_RATES.iter().position(|&rate| rate == sample_rate).ok_or_else(|| {
            let rates = SAMPLE_RATES.map(|rate| rate.to_string()).join(", ");
            Error::Spec(format!("AC-3 has no sample rate of {sample_rate} Hz, only {rates}"))
        })?;
        let (channel_mode, lfe) = channel_mode(layout)
            .ok_or_else(|| Error::Spec(format!("AC-3 has no layout for {} sound; 5.1 is the largest", layout.name())))?;
        let index = check_rate(bit_rate)?;
        if !(1..=31).contains(&dialogue_level) {
            return Err(Error::Spec(format!("a dialogue level of {dialogue_level} is outside 1 to 31 dB below full scale")));
        }
        let order = coded_order(layout);
        let channels = order.len();
        let full = channels - usize::from(lfe);
        let kinds = (0..channels).map(|c| if c < full { Kind::Full(253) } else { Kind::Low });
        let kinds = std::iter::once(Kind::Coupling(37, 253)).chain(kinds);
        let tools = Tools::new(sample_rate);
        // Two channels share a transform of the ear model.
        let listeners = order.chunks(2).map(|channels| Listener::new(channels.len())).collect();
        // Left and right are heard together, all others by themselves.
        let heard = if channel_mode == 2 { channels - 1 } else { channels };
        Ok(Ac3Encoder {
            stream: Stream { rate_code: rate_code as u8, channel_mode, lfe, dialogue_level },
            lengths: Lengths::new(sample_rate, index),
            heard: (0..heard).map(|_| Heard::new()).collect(),
            listeners,
            analysis: Analysis::new(),
            search: Search::new(rate_code as u8, tools.partitions),
            tools,
            parts: kinds.map(Part::new).collect(),
            coupled_from: (full > 1).then(|| coupling::lowest(sample_rate)),
            allocation: Allocation::default(),
            spectra: vec![[[0.0; BLOCK]; BLOCKS]; channels + if channel_mode == 2 { 2 } else { 0 }],
            apart: [[[[0.0; BANDS]; 2]; BLOCKS]; 2],
            input: vec![vec![0.0; BEFORE]; channels],
            order,
            given: 0,
            made: 0,
            finished: false,
        })
    }

    /// Samples per channel to drop at the start of the decoded sound.
    pub fn delay(&self) -> u32 {
        DELAY as u32
    }

    /// Samples per channel in a frame.
    pub fn frame_samples(&self) -> u32 {
        FRAME as u32
    }

    /// Take interleaved samples, any number for all channels, with ±1.0 as full
    /// scale. Gives the frames that are complete, often none.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Vec<Vec<u8>>, Error> {
        if self.finished {
            return Err(Error::Encode("the AC-3 encoder is finished and takes no more samples".into()));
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
        self.given += (samples.len() / channels) as u64;
        let mut frames = Vec::new();
        self.encode_all(&mut frames);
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
        let all = (self.given + DELAY as u64).div_ceil(FRAME as u64);
        let missing = (all - self.made) as usize;
        if missing > 0 {
            for channel in &mut self.input {
                channel.resize(BEFORE + (missing - 1) * FRAME + AFTER, 0.0);
            }
            self.encode_all(&mut frames);
        }
        Ok(frames)
    }

    /// Encode every frame whose samples are there.
    fn encode_all(&mut self, frames: &mut Vec<Vec<u8>>) {
        let mut start = BEFORE;
        while self.input[0].len() >= start + AFTER {
            frames.push(self.encode_frame(start));
            self.made += 1;
            start += FRAME;
        }
        for channel in &mut self.input {
            channel.drain(..start - BEFORE);
        }
    }

    /// The frame whose new samples begin at `start` of the input.
    fn encode_frame(&mut self, start: usize) -> Vec<u8> {
        let paired = if self.stream.channel_mode == 2 { 2 } else { 0 };
        // The mean and the difference of a pair come after it.
        let (first, others) = self.spectra.split_at_mut(paired);
        let spectra = first.iter_mut().chain(others.iter_mut().skip(paired));
        self.analysis.run(self.input.iter().zip(spectra).flat_map(|(input, spectra)| {
            spectra.iter_mut().enumerate().map(move |(n, spectrum)| (window(input, start, n), spectrum))
        }));
        if let [left, right, middle, side, ..] = &mut self.spectra[..] {
            if paired == 2 {
                avx2::run(Join { left, right, middle, side });
            }
        }
        let input: Vec<&[f32]> = self.input.iter().map(Vec::as_slice).collect();
        let mut rest = &mut self.heard[..];
        let mut views = &self.spectra[..];
        for (i, (listener, input)) in self.listeners.iter_mut().zip(input.chunks(2)).enumerate() {
            let pair = self.stream.channel_mode == 2 && i == 0;
            let (heard, others) = std::mem::take(&mut rest).split_at_mut(if pair { 1 } else { input.len() });
            let (own, other_views) = views.split_at(if pair { VIEWS } else { input.len() });
            listener.listen(&self.tools, input, own, start, heard);
            (rest, views) = (others, other_views);
        }
        let length = self.lengths.next();
        let mut allocation = std::mem::take(&mut self.allocation);
        // What the frame is made of is decided at the price of the last one. If
        // that turns out far off, decide again.
        let mut price = self.search.price;
        let mut again = MOST_AGAIN;
        let mut tight = false;
        let bytes = loop {
            let (sums, coupling) = self.decide(start, f64::from(price).exp2() as f32, tight);
            let coupling = coupling.as_ref();
            let parts = &mut self.parts[usize::from(coupling.is_none())..];
            let side = Frame { stream: &self.stream, length, parts, sums, coupling }.side_bits();
            let room = length.bits().saturating_sub(side.total());
            let limits = frame::Limits::new(length, side);
            if price < HIGHEST && limits.arrange(&[0; BLOCKS], 0).is_none() {
                // At the lowest rates there can be no room for the exponents
                // alone. The dearer a bit is, the fewer of them there are.
                price += DEARER;
                tight = true;
                continue;
            }
            self.search.run(parts, room, &mut allocation, |mantissas, changes| limits.arrange(mantissas, changes).is_some());
            if again == 0 || tight || (self.search.price - price).abs() < FAR_OFF {
                break Frame { stream: &self.stream, length, parts, sums, coupling }.write(&self.search, &allocation, &limits);
            }
            again -= 1;
            // The decisions at one price can lead to another that leads back to
            // the first. The last try is made in between.
            price = if again == 0 { 0.5 * (price + self.search.price) } else { self.search.price };
        };
        self.allocation = allocation;
        bytes
    }

    /// Everything about a frame but the quantizers. Gives the bands in which a
    /// pair is sent as sum and difference, and how channels are coupled. In a
    /// `tight` frame every bit for exponents matters.
    fn decide(&mut self, start: usize, price: f32, tight: bool) -> ([bool; 4], Option<Coupling>) {
        let paired = if self.stream.channel_mode == 2 { 2 } else { 0 };
        for (c, part) in self.parts[1..].iter_mut().enumerate() {
            part.short = [false; BLOCKS];
            part.spectra = self.spectra[if c < paired { c } else { c + paired }];
        }
        let rough = &Rough::new(price, &self.tools.partitions);
        self.choose_transforms(start, rough);
        let mut sums = [false; 4];
        let parts = &mut self.parts[1..];
        if paired == 2 {
            if let ([left, right, ..], Some(heard), [_, _, middle, side, ..]) = (&mut *parts, self.heard.first(), &self.spectra[..]) {
                sums = SettlePair { heard, left, right, middle, side, rough, apart: &mut self.apart }.run();
            }
        }
        for (i, part) in parts.iter_mut().enumerate() {
            let heard = &self.heard[if i < paired { 0 } else { i - paired / 2 }];
            part.steady = std::array::from_fn(|n| heard.is_steady(n));
        }
        // The others are heard by themselves.
        for (part, heard) in parts[paired..].iter_mut().zip(&self.heard[paired / 2..]) {
            part.audibility = std::array::from_fn(|n| heard.of(0, n));
            let more = if part.kind == Kind::Low { LOW_CHANNEL } else { SINGLE_CHANNEL };
            for band in part.audibility.iter_mut().flatten().flatten() {
                *band *= more;
            }
        }
        let coupling = self.set_bandwidth(sums, rough);
        for i in usize::from(coupling.is_none())..self.parts.len() {
            let (done, rest) = self.parts.split_at_mut(i);
            let leader = done.last().filter(|_| rest[0].twin == Twin::Follower);
            rest[0].prepare(leader, rough, tight);
        }
        (sums, coupling)
    }

    /// Blocks with a sudden onset get short transforms where that is cheaper.
    /// Otherwise their noise is spread over both halves.
    fn choose_transforms(&mut self, start: usize, rough: &Rough) {
        let mut first = 0;
        for (i, heard) in self.heard.iter_mut().enumerate() {
            let channels = first..first + if self.stream.channel_mode == 2 && i == 0 { 2 } else { 1 };
            first = channels.end;
            let parts = &mut self.parts[1..][channels.clone()];
            heard.short = [false; BLOCKS];
            for n in (0..BLOCKS).filter(|&n| heard.onset[n]) {
                let mut short = [[0.0; BLOCK]; 2];
                let (mut gain, mut bins) = (0.0, 0);
                // The low frequency channel has no short transforms.
                let may = parts[0].kind != Kind::Low;
                for (v, part) in parts.iter().enumerate().filter(|_| may) {
                    self.analysis.run_short(window(&self.input[channels.start + v], start, n), &mut short[v]);
                    let halves = &heard.audibility[v][n];
                    gain += avx2::run(ShortGain { long: &part.spectra[n], short: &short[v], halves, partitions: &self.tools.partitions, rough });
                    bins += part.kind.bins().len();
                }
                if may && gain > rough.price * SHORT_BITS * bins as f32 {
                    for (part, short) in parts.iter_mut().zip(short) {
                        part.short[n] = true;
                        part.spectra[n] = short;
                    }
                    heard.short[n] = true;
                }
            }
        }
    }

    /// Leave out what is too high to be worth its bits, and couple channels
    /// where that is cheaper.
    fn set_bandwidth(&mut self, sums: [bool; 4], rough: &Rough) -> Option<Coupling> {
        let full = self.parts.len() - 1 - usize::from(self.stream.lfe);
        let (shared, parts) = self.parts.split_at_mut(1);
        let parts = &mut parts[..full];
        // Left and right end at the same place, or there would be sums without
        // a difference.
        let together = if self.stream.channel_mode == 2 { 2 } else { 1 };
        let partitions = &self.tools.partitions;
        let costs: Vec<Costs> = parts.chunks(together).map(|parts| weigh(parts, partitions, rough)).collect();
        let mut coupling = None;
        if let (Some(lowest), Twin::None) = (self.coupled_from, parts[0].twin) {
            // Only channels with the same transforms can share coefficients.
            let alike = |part: &&Part| parts.iter().filter(|other| other.short == part.short).count();
            let short = parts.iter().max_by_key(alike).map_or([false; BLOCKS], |part| part.short);
            let members = parts.iter().enumerate().filter(|(_, part)| part.short == short);
            let mut members: Vec<Member> =
                members.map(|(channel, part)| Member { channel, spectra: &part.spectra, audibility: &part.audibility, steady: part.steady }).collect();
            // Left and right may be a sum and a difference by now.
            let mut spectra;
            if let (2, [left, right, ..], [part_of_left, part_of_right]) = (together, &self.spectra[..], &*parts) {
                if short.contains(&true) {
                    spectra = [part_of_left.spectra, part_of_right.spectra];
                    take_apart(sums, &mut spectra);
                    let [left, right] = &spectra;
                    [members[0].spectra, members[1].spectra] = [left, right];
                } else {
                    [members[0].spectra, members[1].spectra] = [left, right];
                }
                [members[0].audibility, members[1].audibility] = self.apart.each_ref();
            }
            let apart: Vec<&Costs> = costs.iter().enumerate().filter(|(i, _)| together == 2 || parts[*i].short == short).map(|(_, costs)| costs).collect();
            shared[0].short = short;
            coupling = coupling::couple(&members, together == 2, &apart, lowest, partitions, rough, &mut shared[0]);
        }
        for (i, (parts, costs)) in parts.chunks_mut(together).zip(&costs).enumerate() {
            let mut best = (0.0, FIRST_END);
            let mut gain = 0.0;
            for band in FIRST_END..BANDS {
                gain += costs.left_out[band] - costs.sent[band];
                if gain > best.0 {
                    best = (gain, band + 1);
                }
            }
            let mut kind = Kind::Full(usize::from(BAND_START[best.1]));
            if let Some(coupling) = coupling.as_ref().filter(|coupling| coupling.members[i]) {
                kind = coupling.own_kind();
            }
            for part in parts {
                part.kind = kind;
            }
        }
        coupling
    }
}

/// Works out what every band of one or two channels costs.
fn weigh(parts: &[Part], partitions: &listen::Bands, rough: &Rough) -> Costs {
    let mut sums = Sums::NONE;
    for part in parts {
        let mut bins = [[0.0; BLOCK]; 2];
        for n in (0..BLOCKS).step_by(2) {
            for (i, bins) in bins.iter_mut().enumerate() {
                if n == 0 || !part.steady[n + i] || !part.steady[n + i - 1] {
                    *bins = by_bin(&part.audibility[n + i]);
                }
            }
            rough.add([&part.spectra[n], &part.spectra[n + 1]], bins.each_ref(), &mut sums);
        }
    }
    let mut costs = Costs { sent: rough.costs(&sums), left_out: rough.all_lost(&sums) };
    for (band, partitions) in partitions.iter().enumerate() {
        costs.sent[band] += rough.price * EXPONENT_BITS * (parts.len() * bins_of(band).len()) as f32;
        costs.left_out[band] = audible(costs.left_out[band], (parts.len() * BLOCKS) as f32 * partitions);
    }
    costs
}

/// Makes left and right of a mean and half a difference, in the bands that
/// have them.
fn take_apart(sums: [bool; 4], [left, right]: &mut [Spectra; 2]) {
    for (_, ends) in sums.iter().zip(SUM_BANDS.windows(2)).filter(|(&sum, _)| sum) {
        let bins = usize::from(BAND_START[ends[0]])..usize::from(BAND_START[ends[1]]);
        for (left, right) in left.iter_mut().zip(&mut *right) {
            for (l, r) in left[bins.clone()].iter_mut().zip(&mut right[bins.clone()]) {
                (*l, *r) = (*l + *r, *l - *r);
            }
        }
    }
}

/// The samples a block's transform covers.
fn window(input: &[f32], start: usize, block: usize) -> &[f32; WINDOW] {
    input[start + block * BLOCK - BLOCK..].first_chunk().expect("a whole window of samples")
}

/// How much cheaper short transforms are in a block.
struct ShortGain<'a> {
    long: &'a Spectrum,
    short: &'a Spectrum,
    halves: &'a Halves,
    partitions: &'a listen::Bands,
    rough: &'a Rough,
}

impl Kernel for ShortGain<'_> {
    type Output = f32;

    #[inline(always)]
    fn run(self) -> f32 {
        let ShortGain { long, short, halves, partitions, rough } = self;
        let mean = mean(halves);
        let gain = |band: usize| {
            let partitions = partitions[band];
            rough.band(long, &mean, band, partitions) - rough.band(short, halves, band, partitions)
        };
        (0..BANDS).map(gain).sum()
    }
}

/// Bits that short transforms cost for each coefficient apart from mantissas:
/// they need exponents of their own.
const SHORT_BITS: f32 = 1.0;
/// How far the log2 of a price may be off, and how often to decide again.
const FAR_OFF: f32 = 3.5;
const MOST_AGAIN: usize = 2;
/// What is added to the log2 of a price to make a frame smaller, and the highest
/// price.
const DEARER: f32 = 4.0;
const HIGHEST: f32 = 60.0;

/// The bin at which the narrowest channel ends, and its band.
const NARROWEST: usize = 73;
const FIRST_END: usize = BAND_OF_BIN[NARROWEST] as usize;
/// Bits that the exponents take for each coefficient and frame, more or less.
const EXPONENT_BITS: f32 = 2.0;
/// How much more audible noise is in a single channel than one view of it says.
const SINGLE_CHANNEL: f32 = 1.5;
/// The same for the low frequency channel. Its seven coefficients take next to
/// no bits, and the model sees only the coarsest outline of it.
const LOW_CHANNEL: f32 = 12.0;

/// Works out how audible noise is in left, right, their mean or half their
/// difference, if these are what is sent. It is heard in every view it reaches:
/// noise in the left channel is also in the mean and in half the difference, at
/// a quarter of its power, and noise in the mean is as loud in left and right.
struct Hear<'a> {
    heard: &'a Heard,
    block: usize,
    way: usize,
}

impl Kernel for Hear<'_> {
    type Output = Halves;

    #[inline(always)]
    fn run(self) -> Halves {
        let Hear { heard, block, way } = self;
        let mut out = heard.of(way, block);
        let (others, share) = if way < 2 { ([2, 3], 0.25) } else { ([0, 1], 1.0) };
        let [a, b] = others.map(|view| heard.of(view, block));
        for (out, (a, b)) in out.iter_mut().zip(a.iter().zip(&b)) {
            for (out, (a, b)) in out.iter_mut().zip(a.iter().zip(b)) {
                *out += share * (a + b);
            }
        }
        out
    }
}

/// The bands of a pair that can have a sum and a difference (table 6.25), by
/// the bands of the bit allocation.
const SUM_BANDS: [usize; 5] =
    [BAND_OF_BIN[13] as usize, BAND_OF_BIN[25] as usize, BAND_OF_BIN[37] as usize, BAND_OF_BIN[61] as usize, BANDS];

/// Whether the side of a pair is so faint that leaving it out is no loss.
struct IsMiddleOnly<'a> {
    heard: &'a Heard,
    side: &'a Spectra,
    rough: &'a Rough,
}

impl Kernel for IsMiddleOnly<'_> {
    type Output = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let IsMiddleOnly { heard, side, rough } = self;
        side.iter().enumerate().all(|(n, side)| {
            let audibility = heard.of(VIEWS - 1, n);
            (0..BANDS).all(|band| lost(side, &audibility, band) <= FAINT * rough.worthwhile[band])
        })
    }
}

/// Share of the noise worth leaving that a side left out may come to.
const FAINT: f32 = 0.1;

/// Mean and half the difference of the coefficients of a pair.
struct Join<'a> {
    left: &'a Spectra,
    right: &'a Spectra,
    middle: &'a mut Spectra,
    side: &'a mut Spectra,
}

impl Kernel for Join<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Join { left, right, middle, side } = self;
        for n in 0..BLOCKS {
            let sent = middle[n].iter_mut().zip(&mut side[n]);
            for ((m, s), (l, r)) in sent.zip(left[n].iter().zip(&right[n])) {
                *m = 0.5 * (l + r);
                *s = 0.5 * (l - r);
            }
        }
    }
}

/// Decides in which bands a pair is sent as mean and half the difference, which
/// is what is told, and works out how audible noise is in what is sent.
struct SettlePair<'a> {
    heard: &'a Heard,
    left: &'a mut Part,
    right: &'a mut Part,
    middle: &'a Spectra,
    side: &'a Spectra,
    rough: &'a Rough,
    /// How audible noise is in left and right by themselves.
    apart: &'a mut [[Halves; BLOCKS]; 2],
}

impl SettlePair<'_> {
    fn run(self) -> [bool; 4] {
        let SettlePair { heard, left, right, middle, side, rough, apart } = self;
        // Short transforms are not among those there already.
        let mut other;
        let (middle, side) = if left.short.contains(&true) {
            other = [*middle, *side];
            let [middle, side] = &mut other;
            avx2::run(Join { left: &left.spectra, right: &right.spectra, middle, side });
            (&*middle, &*side)
        } else {
            (middle, side)
        };
        [left.twin, right.twin] = [Twin::None; 2];
        if avx2::run(IsMiddleOnly { heard, side, rough }) {
            [left.twin, right.twin] = [Twin::Leader, Twin::Follower];
            for (n, middle) in middle.iter().enumerate() {
                left.spectra[n] = *middle;
                right.spectra[n] = [0.0; BLOCK];
                right.spectra[n][..APART].copy_from_slice(&middle[..APART]);
                let [l, r, m, _]: [Halves; VIEWS] = std::array::from_fn(|view| heard.of(view, n));
                for half in 0..2 {
                    for band in 0..BANDS {
                        // Both send the same noise in the lowest bands.
                        let share = if band < APART { 0.5 } else { 1.0 };
                        let sum = share * (l[half][band] + r[half][band] + m[half][band]);
                        left.audibility[n][half][band] = sum;
                        right.audibility[n][half][band] = sum;
                    }
                }
            }
            return [true; 4];
        }
        let alike = |n: usize| heard.is_steady(n);
        let mut joint = [[[[0.0; BANDS]; 2]; BLOCKS]; 2];
        for n in 0..BLOCKS {
            for (way, view) in apart.iter_mut().chain(&mut joint).enumerate() {
                view[n] = if alike(n) { view[n - 1] } else { avx2::run(Hear { heard, block: n, way }) };
            }
        }
        // Every other block is enough to tell which way is cheaper.
        let mut costs = [[0.0; BANDS]; 2];
        let ways = [([&left.spectra, &right.spectra], &*apart), ([middle, side], &joint)];
        for (costs, (spectra, audibility)) in costs.iter_mut().zip(ways) {
            let mut sums = Sums::NONE;
            let mut bins = [[0.0; BLOCK]; 2];
            for n in (0..BLOCKS).step_by(2) {
                if n == 0 || !alike(n) || !alike(n - 1) {
                    bins = [by_bin(&audibility[0][n]), by_bin(&audibility[1][n])];
                }
                rough.add([&spectra[0][n], &spectra[1][n]], bins.each_ref(), &mut sums);
            }
            *costs = rough.costs(&sums);
        }
        let mut sums = [false; 4];
        [left.audibility, right.audibility] = *apart;
        for (joined, ends) in sums.iter_mut().zip(SUM_BANDS.windows(2)) {
            let bands = ends[0]..ends[1];
            *joined = sum(&costs[1][bands.clone()]) < sum(&costs[0][bands.clone()]);
            if !*joined {
                continue;
            }
            let bins = usize::from(BAND_START[ends[0]])..usize::from(BAND_START[ends[1]]);
            for (part, (spectra, audibility)) in [&mut *left, &mut *right].into_iter().zip([middle, side].into_iter().zip(&joint)) {
                for n in 0..BLOCKS {
                    part.spectra[n][bins.clone()].copy_from_slice(&spectra[n][bins.clone()]);
                    for (half, joint) in part.audibility[n].iter_mut().zip(&audibility[n]) {
                        half[bands.clone()].copy_from_slice(&joint[bands.clone()]);
                    }
                }
            }
        }
        sums
    }
}

/// The index of a bit rate.
fn check_rate(rate: u32) -> Result<usize, Error> {
    if let Some(index) = bit_rates().position(|r| r == rate) {
        return Ok(index);
    }
    let rates: Vec<u32> = bit_rates().collect();
    let above = rates.partition_point(|&r| r < rate);
    let nearest = match above {
        0 => format!("the lowest are {} and {}", rates[0], rates[1]),
        19 => format!("the highest are {} and {}", rates[17], rates[18]),
        _ => format!("the nearest are {} and {}", rates[above - 1], rates[above]),
    };
    Err(Error::Spec(format!("AC-3 has no bit rate of {rate} b/s; {nearest}")))
}
