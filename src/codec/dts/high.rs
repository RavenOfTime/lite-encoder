//! Twice the sampling rate (X96, clause 6.2): 32 more bands above those of the
//! core, and what is missing in the core's own ones.

use super::bits::{crc16, BitReader};
use super::channels::{
    joint, predict, shared, Bands, Damage, Manner, ScaleReader, Span, CODES, HISTORY,
};
use super::huffman::BOOKS;
use super::quantizer::{read_block, scaled, Step};
use super::tables::{FINE_STEPS, STEPS};
use super::vectors::{PREDICTORS, SHAPES};

const SYNC_WORD: u32 = 0x1d95_f262;

/// Bands of the filter bank for twice the rate.
pub(super) const BANDS: usize = 64;

/// The first revision that says nothing about the first band, and the last
/// one that decoders of this edition of the standard can read.
const REVISION: u32 = 8;

/// How one channel is coded, for the length of a frame (table 6-4).
#[derive(Clone, Default)]
struct Coding {
    /// The band after the last with samples of its own.
    end: usize,
    /// One more than the channel to take the bands above from, or 0. The
    /// channels of the sets before count too.
    joint: usize,
    /// Where the bands of that channel end.
    joint_end: usize,
    scale_book: usize,
    allocation_book: usize,
    /// By the bit allocation less one, as in the core: which code.
    select: [u8; 10],
}

/// What a subframe says about one channel (table 6-9).
#[derive(Clone)]
struct Side {
    /// By band: the predictor's number, or -1 for none.
    predictor: [i16; BANDS],
    allocation: [u8; BANDS],
    /// The scale factor, or the one for a shared band.
    scales: [i32; BANDS],
}

/// Noise for bands that have only a loudness. The standard wants numbers that
/// are spread evenly, and does not say which ones. But when lossless sound is
/// on top of them they matter. With those of the generator that the C standard
/// has as its example, samples of a file come out right.
struct Noise(u32);

impl Noise {
    /// Between plus and minus half of `scale`.
    fn next(&mut self, scale: i32) -> i32 {
        self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let number = i64::from(self.0 & 0x7fff_ffff) - (1 << 30);
        ((number * i64::from(scale) + (1 << 30)) >> 31) as i32
    }
}

/// Channels that are coded together.
struct Set {
    codings: Vec<Coding>,
    /// At least as many as there are codings.
    channels: Vec<Bands<BANDS>>,
}

/// The bands of all channels, on top of those of the core and of the
/// extensions for more channels.
pub(super) struct High {
    sets: Vec<Set>,
    noise: Noise,
}

/// What of the headers is the same for all sets.
struct Common {
    /// Where the sets start and end.
    places: Vec<std::ops::Range<usize>>,
    channels: Vec<usize>,
    has_first_band: bool,
    /// Whether the sets have headers with a size, as in the substream, and with
    /// a checksum.
    is_sized: bool,
    has_checksum: bool,
}

/// Whether the extension starts with `data`, which goes on to the frame's end.
pub(super) fn starts(data: &[u8]) -> bool {
    let mut r = BitReader::new(data);
    r.read(32) == SYNC_WORD && r.read(12) as usize + 1 == data.len()
}

/// Reads the header in a core frame (table 6-1).
fn read_core_header(data: &[u8], channels: usize) -> Result<Common, Damage> {
    let mut r = BitReader::new(data);
    r.skip(44);
    let revision = r.read(4);
    if revision > REVISION {
        return Err("the extension to twice the rate is of an unknown revision");
    }
    Ok(Common {
        places: std::iter::once(6..data.len()).collect(),
        channels: vec![channels],
        has_first_band: revision < REVISION,
        is_sized: false,
        has_checksum: false,
    })
}

/// Reads the one in the substream (table 6-3).
fn read_header(data: &[u8]) -> Result<Common, Damage> {
    let mut r = BitReader::new(data);
    if r.read(32) != SYNC_WORD {
        return Err("the extension to twice the rate does not start as it should");
    }
    let size = r.read(6) as usize + 1;
    if data.get(4..size).is_none_or(|header| crc16(header) != 0) {
        return Err("the header of the extension to twice the rate is damaged");
    }
    let revision = r.read(4);
    if revision > REVISION {
        return Err("the extension to twice the rate is of an unknown revision");
    }
    let has_checksum = r.flag();
    let count = r.read(2) as usize + 1;
    let mut start = size;
    let places: Vec<_> = (0..count)
        .map(|_| {
            let place = start..start + r.read(12) as usize + 1;
            start = place.end;
            place
        })
        .collect();
    let channels = (0..count).map(|_| r.read(3) as usize + 1).collect();
    let has_first_band = revision < REVISION;
    Ok(Common { places, channels, has_first_band, is_sized: true, has_checksum })
}

impl High {
    pub(super) fn new() -> Self {
        High { sets: Vec::new(), noise: Noise(1) }
    }

    pub(super) fn forget(&mut self) {
        self.sets.iter_mut().flat_map(|set| &mut set.channels).for_each(Bands::forget);
    }

    /// Nothing is above the core in this frame.
    pub(super) fn clear(&mut self) {
        self.sets.iter_mut().for_each(|set| set.codings.clear());
    }

    /// The bands of all channels, in the order of the core and then of the
    /// sets of more channels.
    pub(super) fn active(&self) -> impl Iterator<Item = &Bands<BANDS>> {
        self.sets.iter().flat_map(Set::active)
    }

    /// Reads the extension of a frame, from the core if `core_channels` says
    /// how many of them it has, or from the substream.
    pub(super) fn read(
        &mut self,
        data: &[u8],
        core_channels: Option<usize>,
        spans: &[Span],
        manner: Manner,
        keeps_history: bool,
    ) -> Result<(), Damage> {
        self.clear();
        let common = match core_channels {
            Some(channels) => read_core_header(data, channels)?,
            None => read_header(data)?,
        };
        if self.sets.len() < common.places.len() {
            let empty = || Set { codings: Vec::new(), channels: Vec::new() };
            self.sets.resize_with(common.places.len(), empty);
        }
        for (index, (place, &channels)) in common.places.iter().zip(&common.channels).enumerate() {
            let data = data.get(place.clone()).ok_or("a set of channels ends early")?;
            let (before, set) = self.sets.split_at_mut(index);
            set[0].read(
                data,
                channels,
                before,
                &common,
                spans,
                manner,
                keeps_history,
                &mut self.noise,
            )?;
        }
        Ok(())
    }
}

impl Set {
    fn active(&self) -> impl Iterator<Item = &Bands<BANDS>> {
        self.channels.iter().take(self.codings.len())
    }

    #[allow(clippy::too_many_arguments)]
    fn read(
        &mut self,
        data: &[u8],
        channels: usize,
        before: &[Set],
        common: &Common,
        spans: &[Span],
        manner: Manner,
        keeps_history: bool,
        noise: &mut Noise,
    ) -> Result<(), Damage> {
        let mut r = BitReader::new(data);
        let mut size = 0;
        if common.is_sized {
            size = r.read(7) as usize + 1;
            if common.has_checksum && data.get(..size).is_none_or(|header| crc16(header) != 0) {
                return Err("the header of a set of channels is damaged");
            }
        }
        let is_large = r.flag();
        let first = if common.has_first_band { r.read(5) as usize } else { 32 };
        let ends: Vec<usize> =
            before.iter().flat_map(|set| &set.codings).map(|coding| coding.end).collect();
        let codings = read_codings(&mut r, channels, ends, is_large)?;
        if common.is_sized {
            r.seek(8 * size);
        } else if manner.has_checksums {
            r.skip(16);
        }
        if self.channels.len() < channels {
            self.channels.resize_with(channels, Bands::new);
        }
        self.channels.iter_mut().for_each(|bands| bands.start(keeps_history));
        let mut slots = 0;
        let before: Vec<&Bands<BANDS>> = before.iter().flat_map(Set::active).collect();
        for &span in spans {
            let sides = read_side(&mut r, &codings, first, is_large)?;
            if manner.has_checksums {
                r.skip(16);
            }
            read_shapes(&mut r, &codings, &sides, &mut self.channels, first, span, noise);
            read_samples(&mut r, &codings, &sides, &mut self.channels, first, span, manner)?;
            complete(&codings, &sides, &before, &mut self.channels, first, span);
            slots = span.start + 8 * span.blocks;
        }
        self.channels.iter_mut().for_each(|bands| bands.keep_history(slots));
        self.codings = codings;
        Ok(())
    }
}

fn read_codings(
    r: &mut BitReader,
    channels: usize,
    mut ends: Vec<usize>,
    is_large: bool,
) -> Result<Vec<Coding>, Damage> {
    let mut all = vec![Coding::default(); channels];
    all.iter_mut().for_each(|coding| coding.end = r.read(6) as usize + 1);
    let first_source = ends.len().saturating_sub(1);
    all.iter_mut().for_each(|coding| coding.joint = joint(r.read(3), first_source));
    all.iter_mut().for_each(|coding| coding.scale_book = r.read(3) as usize);
    all.iter_mut().for_each(|coding| coding.allocation_book = r.read(3) as usize);
    for (index, count) in CODES.into_iter().enumerate().take(if is_large { 10 } else { 6 }) {
        let bits = (count + 1).ilog2();
        all.iter_mut().for_each(|coding| coding.select[index] = r.read(bits) as u8);
    }
    let is_wrong = |(channel, coding): (usize, &Coding)| {
        coding.end < 32 || coding.joint > ends.len() + channel || coding.scale_book > 5
    };
    if r.overrun() || all.iter().enumerate().any(is_wrong) {
        return Err("a channel's header has values that are not allowed");
    }
    ends.extend(all.iter().map(|coding| coding.end));
    for coding in all.iter_mut().filter(|coding| coding.joint > 0) {
        coding.joint_end = ends[coding.joint - 1];
    }
    Ok(all)
}

fn read_side(
    r: &mut BitReader,
    codings: &[Coding],
    first: usize,
    is_large: bool,
) -> Result<Vec<Side>, Damage> {
    let books = &*BOOKS;
    let empty = Side { predictor: [-1; BANDS], allocation: [0; BANDS], scales: [0; BANDS] };
    let mut sides = vec![empty; codings.len()];
    for (side, coding) in sides.iter_mut().zip(codings) {
        for predictor in &mut side.predictor[first..coding.end] {
            *predictor = r.read(1) as i16 - 1;
        }
    }
    for predictor in sides.iter_mut().flat_map(|side| &mut side.predictor) {
        if *predictor == 0 {
            *predictor = r.read(12) as i16;
        }
    }
    // The differences have the same codes as samples of so many levels.
    let books_here = &books.samples[if is_large { 7 } else { 5 }];
    let (bits, limit) = if is_large { (4, 15) } else { (3, 7) };
    for (side, coding) in sides.iter_mut().zip(codings) {
        let mut number = 0;
        for allocation in &mut side.allocation[first..coding.end] {
            number = match books_here.get(coding.allocation_book) {
                Some(book) => number + book.read(r),
                None => r.read(bits) as i32,
            };
            if !(0..=limit).contains(&number) {
                return Err("a bit allocation is outside of its table");
            }
            *allocation = number as u8;
        }
    }
    for (side, coding) in sides.iter_mut().zip(codings) {
        let mut scales = ScaleReader::new(books, coding.scale_book);
        for scale in &mut side.scales[first..coding.end] {
            *scale = scales.read(r)?;
        }
    }
    let mut joint_books = [0; 8];
    for (channel, _) in codings.iter().enumerate().filter(|(_, coding)| coding.joint > 0) {
        joint_books[channel] = r.read(3) as usize;
    }
    for (channel, coding) in codings.iter().enumerate().filter(|(_, coding)| coding.joint > 0) {
        if joint_books[channel] == 7 {
            return Err("a code for joint scale factors is not allowed");
        }
        let scales = ScaleReader::new(books, joint_books[channel]);
        for band in coding.end..coding.joint_end {
            sides[channel].scales[band] = scales.read_joint(r)?;
        }
    }
    if r.overrun() { Err("a subframe ends early") } else { Ok(sides) }
}

/// Where the samples of a subframe are in a band.
fn place(span: Span) -> std::ops::Range<usize> {
    HISTORY + span.start..HISTORY + span.start + 8 * span.blocks
}

/// Reads the bands whose samples are shapes from a list, and makes the noise
/// (first part of table 6-10).
fn read_shapes(
    r: &mut BitReader,
    codings: &[Coding],
    sides: &[Side],
    channels: &mut [Bands<BANDS>],
    first: usize,
    span: Span,
    noise: &mut Noise,
) {
    for ((coding, side), channel) in codings.iter().zip(sides).zip(channels) {
        for band in first..coding.end {
            let samples = &mut channel.samples[band][place(span)];
            let scale = side.scales[band];
            match side.allocation[band] {
                0 => samples.iter_mut().for_each(|out| *out = noise.next(scale)),
                1 => {
                    for samples in samples.chunks_mut(16) {
                        let shape = &SHAPES[r.read(10) as usize];
                        for (out, &sample) in samples.iter_mut().zip(shape) {
                            *out = (scale * i32::from(sample) + 8) >> 4;
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Reads the other samples of a subframe (second part of table 6-10).
fn read_samples(
    r: &mut BitReader,
    codings: &[Coding],
    sides: &[Side],
    channels: &mut [Bands<BANDS>],
    first: usize,
    span: Span,
    manner: Manner,
) -> Result<(), Damage> {
    let books = &*BOOKS;
    let steps = if manner.is_fine { &FINE_STEPS } else { &STEPS };
    for block in 0..span.blocks {
        let start = HISTORY + span.start + 8 * block;
        for ((coding, side), channel) in codings.iter().zip(sides).zip(channels.iter_mut()) {
            for band in first..coding.end {
                // One less than here is what it would be in the core.
                let Some(allocation @ 1..) = usize::from(side.allocation[band]).checked_sub(1)
                else {
                    continue;
                };
                let numbers = match coding.select.get(allocation - 1) {
                    Some(&code) if code < CODES[allocation - 1] => {
                        let book = &books.samples[allocation - 1][usize::from(code)];
                        std::array::from_fn(|_| book.read(r))
                    }
                    _ => read_block(r, allocation)?,
                };
                let step = Step::new(steps[allocation], side.scales[band]);
                scaled(&numbers, step, &mut channel.samples[band][start..start + 8]);
            }
        }
        if (block + 1 == span.blocks || manner.checks_each_block) && r.read(16) != 0xffff {
            return Err("a check word is wrong");
        }
    }
    if r.overrun() { Err("a subframe ends early") } else { Ok(()) }
}

/// Does the prediction, takes the bands that channels share from where they
/// are, and puts silence in those that nothing is in (last part of table 6-10).
fn complete(
    codings: &[Coding],
    sides: &[Side],
    before: &[&Bands<BANDS>],
    channels: &mut [Bands<BANDS>],
    first: usize,
    span: Span,
) {
    for (index, (coding, side)) in codings.iter().zip(sides).enumerate() {
        let (ours, channel) = channels.split_at_mut(index);
        let samples = &mut channel[0].samples;
        for (samples, &number) in samples.iter_mut().zip(&side.predictor) {
            if let Ok(number) = usize::try_from(number) {
                predict(samples, &PREDICTORS[number], place(span));
            }
        }
        samples[..first].iter_mut().for_each(|samples| samples[place(span)].fill(0));
        samples[coding.end..].iter_mut().for_each(|samples| samples[place(span)].fill(0));
        let Some(source) = coding.joint.checked_sub(1) else { continue };
        let source = match before.get(source) {
            Some(source) => source,
            None => &ours[source - before.len()],
        };
        for band in coding.end..coding.joint_end {
            let scale = i64::from(side.scales[band]);
            let from = &source.samples[band][place(span)];
            for (out, &sample) in samples[band][place(span)].iter_mut().zip(from) {
                *out = shared(sample, scale);
            }
        }
    }
}
