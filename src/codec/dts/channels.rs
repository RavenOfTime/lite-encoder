//! The coded form of a group of channels, which the core, and the extensions
//! for more channels, have in common (clauses 5.4.3 to 5.6, 6.4 and 6.5).

use super::bits::BitReader;
use super::header::CoreHeader;
use super::huffman::{Books, BOOKS};
use super::quantizer::{read_block, scaled, Step};
use super::tables::{FINE_STEPS, JOINT_SCALES, SCALES_6_BIT, SCALES_7_BIT, STEPS};
use super::vectors::{PREDICTORS, SHAPES};

/// Bands of the filter bank.
pub(super) const BANDS: usize = 32;

/// The most samples of a band that a frame has.
pub(super) const SLOTS: usize = 128;

/// How many samples of a band a prediction looks back at.
pub(super) const HISTORY: usize = 4;

/// What is wrong with a frame.
pub(super) type Damage = &'static str;

/// How samples are coded, by the bit allocation less one: how many Huffman
/// codes there are, which is also the number that stands for none of them.
pub(super) const CODES: [u8; 10] = [1, 3, 3, 3, 3, 7, 7, 7, 7, 7];

/// The factors that a Huffman code can bring for its scale factors, in
/// sixteenths (table 5-27).
const ADJUSTMENTS: [i32; 4] = [16, 18, 20, 23];

/// How one channel is coded, for the length of a frame.
#[derive(Clone, Default)]
pub(super) struct Coding {
    /// Bands with samples of their own.
    pub(super) bands: usize,
    /// The first band whose samples are a shape from a list.
    first_shape: usize,
    /// One more than the channel to take the bands above from, or 0. Channels
    /// of the core come first where an extension can take bands from them.
    joint: usize,
    /// How many bands that channel has.
    joint_bands: usize,
    transient_book: usize,
    pub(super) scale_book: usize,
    allocation_book: usize,
    /// By the bit allocation less one: which code, and the factor for the
    /// scale factors in sixteenths.
    select: [u8; 10],
    adjust: [i32; 10],
}

impl Coding {
    /// Reads the header of a group of channels, from the number of bands on
    /// (table 5-21). They can take bands from each other, and from those that
    /// come `before` them. `first_source` is the channel that the lowest number
    /// for that stands for, see [`joint`].
    pub(super) fn read(
        r: &mut BitReader,
        channels: usize,
        before: &[&Coding],
        first_source: usize,
    ) -> Result<Vec<Coding>, Damage> {
        let mut all = vec![Coding { adjust: [16; 10], ..Coding::default() }; channels];
        all.iter_mut().for_each(|coding| coding.bands = r.read(5) as usize + 2);
        all.iter_mut().for_each(|coding| coding.first_shape = r.read(5) as usize + 1);
        all.iter_mut().for_each(|coding| coding.joint = joint(r.read(3), first_source));
        all.iter_mut().for_each(|coding| coding.transient_book = r.read(2) as usize);
        all.iter_mut().for_each(|coding| coding.scale_book = r.read(3) as usize);
        all.iter_mut().for_each(|coding| coding.allocation_book = r.read(3) as usize);
        for (index, count) in CODES.into_iter().enumerate() {
            let bits = (count + 1).ilog2();
            all.iter_mut().for_each(|coding| coding.select[index] = r.read(bits) as u8);
        }
        for (index, count) in CODES.into_iter().enumerate() {
            for coding in all.iter_mut().filter(|coding| coding.select[index] < count) {
                coding.adjust[index] = ADJUSTMENTS[r.read(2) as usize];
            }
        }
        let is_wrong = |(channel, coding): (usize, &Coding)| {
            coding.bands > BANDS
                || coding.first_shape > BANDS
                || coding.joint > before.len() + channel
                || coding.scale_book > 6
                || coding.allocation_book > 6
        };
        if r.overrun() || all.iter().enumerate().any(is_wrong) {
            return Err("a channel's header has values that are not allowed");
        }
        let before = before.iter().copied();
        let bands: Vec<usize> = before.chain(&all).map(|coding| coding.bands).collect();
        for coding in all.iter_mut().filter(|coding| coding.joint > 0) {
            coding.joint_bands = bands[coding.joint - 1];
        }
        Ok(all)
    }
}

/// The channel that another one takes bands from, plus one, or 0 for none,
/// from its number in the stream.
///
/// The numbers of the core, and of the channel behind the listener, count all
/// channels from the core's first one on. In sets of more channels they start
/// with the last channel before the set, as the standard does not say, and
/// streams and ffmpeg have it.
pub(super) fn joint(number: u32, first_source: usize) -> usize {
    if number > 0 { number as usize + first_source } else { 0 }
}

/// What a subframe says about one channel (table 5-28).
#[derive(Clone)]
pub(super) struct Side {
    /// By band: the predictor's number, or -1 for none.
    predictor: [i16; BANDS],
    allocation: [u8; BANDS],
    /// The block of eight samples from which on the second scale factor holds,
    /// or 0 if there is only one.
    pub(super) transient: [u8; BANDS],
    scales: [[i32; 2]; BANDS],
    joint_scales: [i32; BANDS],
}

impl Side {
    const EMPTY: Side = Side {
        predictor: [-1; BANDS],
        allocation: [0; BANDS],
        transient: [0; BANDS],
        scales: [[0; 2]; BANDS],
        joint_scales: [0; BANDS],
    };
}

/// The samples of one channel in `N` bands, for the length of a frame.
pub(super) struct Bands<const N: usize = BANDS> {
    /// The first [`HISTORY`] of each band are the last ones of the frame
    /// before.
    pub(super) samples: Box<[[i32; HISTORY + SLOTS]; N]>,
    /// What will be there for the next frame.
    history: [[i32; HISTORY]; N],
}

impl<const N: usize> Bands<N> {
    pub(super) fn new() -> Self {
        Bands {
            samples: Box::new([[0; HISTORY + SLOTS]; N]),
            history: [[0; HISTORY]; N],
        }
    }

    /// Gets ready for a frame, which may go on from the one before.
    pub(super) fn start(&mut self, keeps_history: bool) {
        for (samples, history) in self.samples.iter_mut().zip(&mut self.history) {
            if !keeps_history {
                *history = [0; HISTORY];
            }
            samples[..HISTORY].copy_from_slice(history);
        }
    }

    /// Notes the last of `slots` samples.
    pub(super) fn keep_history(&mut self, slots: usize) {
        for (samples, history) in self.samples.iter().zip(&mut self.history) {
            history.copy_from_slice(&samples[slots..slots + HISTORY]);
        }
    }

    pub(super) fn forget(&mut self) {
        self.history = [[0; HISTORY]; N];
    }
}

/// Where a subframe lies in its frame, in samples of a band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    pub(super) start: usize,
    /// How many blocks of eight samples it has.
    pub(super) blocks: usize,
}

/// What of the frame's header the coding of the samples depends on.
#[derive(Debug, Clone, Copy)]
pub(super) struct Manner {
    pub(super) has_checksums: bool,
    pub(super) checks_each_block: bool,
    /// Whether the quantizers have the finer steps.
    pub(super) is_fine: bool,
}

impl Manner {
    pub(super) fn of(header: &CoreHeader) -> Self {
        Manner {
            has_checksums: header.has_checksums,
            checks_each_block: header.checks_each_block,
            is_fine: header.rate_code == 31,
        }
    }
}

/// Reads the scale factors of one channel, which can be coded as differences.
pub(super) struct ScaleReader<'a> {
    books: &'a Books,
    book: usize,
    table: &'static [i32],
    index: i32,
}

impl<'a> ScaleReader<'a> {
    pub(super) fn new(books: &'a Books, book: usize) -> Self {
        let table: &[i32] = if book == 6 { &SCALES_7_BIT } else { &SCALES_6_BIT };
        ScaleReader { books, book, table, index: 0 }
    }

    /// The next number as it is written, without the ones before it.
    #[inline]
    fn number(&self, r: &mut BitReader) -> i32 {
        match self.books.scales.get(self.book) {
            Some(book) => book.read(r),
            None => r.read(self.book as u32 + 1) as i32,
        }
    }

    #[inline]
    pub(super) fn read(&mut self, r: &mut BitReader) -> Result<i32, Damage> {
        let number = self.number(r);
        self.index = if self.book < 5 { self.index + number } else { number };
        let scale = usize::try_from(self.index).ok().and_then(|index| self.table.get(index));
        scale.copied().ok_or("a scale factor is outside of its table")
    }

    /// The factor for a band that comes from another channel. These have a
    /// table of their own, and no differences.
    pub(super) fn read_joint(&self, r: &mut BitReader) -> Result<i32, Damage> {
        let index = usize::try_from(self.number(r) + 64).ok();
        let scale = index.and_then(|index| JOINT_SCALES.get(index));
        scale.copied().ok_or("a joint scale factor is outside of its table")
    }
}

/// Channels that are coded together: those of the core, or more of an extension.
pub(super) struct Group {
    pub(super) codings: Vec<Coding>,
    /// By subframe, then by channel.
    pub(super) sides: Vec<Vec<Side>>,
    /// At least as many as there are codings. The others wait for a frame with
    /// more channels.
    pub(super) channels: Vec<Bands>,
}

impl Group {
    pub(super) fn new() -> Self {
        Group { codings: Vec::new(), sides: Vec::new(), channels: Vec::new() }
    }

    pub(super) fn forget(&mut self) {
        self.channels.iter_mut().for_each(Bands::forget);
    }

    /// Gets ready for a frame.
    pub(super) fn start(&mut self, codings: Vec<Coding>, keeps_history: bool) {
        if self.channels.len() < codings.len() {
            self.channels.resize_with(codings.len(), Bands::new);
        }
        self.codings = codings;
        self.sides.clear();
        self.channels.iter_mut().for_each(|bands| bands.start(keeps_history));
    }

    pub(super) fn read_side(&mut self, r: &mut BitReader, span: Span) -> Result<(), Damage> {
        self.sides.push(read_side(r, &self.codings, span.blocks)?);
        Ok(())
    }

    /// Reads the bands whose samples are shapes.
    pub(super) fn read_shapes(&mut self, r: &mut BitReader, span: Span) {
        if let Some(sides) = self.sides.last() {
            read_shapes(r, &self.codings, sides, &mut self.channels, span);
        }
    }

    /// Reads the other samples of a subframe.
    pub(super) fn read_samples(
        &mut self,
        r: &mut BitReader,
        span: Span,
        manner: Manner,
    ) -> Result<(), Damage> {
        if let Some(sides) = self.sides.last() {
            read_samples(r, &self.codings, sides, &mut self.channels, span, manner)?;
            complete(&self.codings, sides, &mut self.channels, span);
        }
        Ok(())
    }

    /// Does what is left at the end of a frame. The channels can take bands
    /// from those that come `before` them.
    pub(super) fn finish(&mut self, spans: &[Span], slots: usize, before: &[&Bands]) {
        for (sides, &span) in self.sides.iter().zip(spans) {
            join(&self.codings, sides, before, &mut self.channels, span);
        }
        self.channels.iter_mut().for_each(|bands| bands.keep_history(slots));
    }

    /// The channels of this frame.
    pub(super) fn active(&self) -> &[Bands] {
        &self.channels[..self.codings.len()]
    }
}

/// Reads what a subframe says about its channels, up to the scale factors for
/// joint bands (table 5-28).
fn read_side(
    r: &mut BitReader,
    codings: &[Coding],
    blocks: usize,
) -> Result<Vec<Side>, Damage> {
    let books = &*BOOKS;
    let mut sides = vec![Side::EMPTY; codings.len()];
    for (side, coding) in sides.iter_mut().zip(codings) {
        for predictor in &mut side.predictor[..coding.bands] {
            *predictor = r.read(1) as i16 - 1;
        }
    }
    for predictor in sides.iter_mut().flat_map(|side| &mut side.predictor) {
        if *predictor == 0 {
            *predictor = r.read(12) as i16;
        }
    }
    for (side, coding) in sides.iter_mut().zip(codings) {
        for allocation in &mut side.allocation[..coding.first_shape] {
            *allocation = match books.allocations.get(coding.allocation_book) {
                Some(book) => book.read(r) as u8,
                None => r.read(coding.allocation_book as u32 - 1) as u8,
            };
            if usize::from(*allocation) >= STEPS.len() {
                return Err("a bit allocation is outside of its table");
            }
        }
    }
    if blocks > 1 {
        for (side, coding) in sides.iter_mut().zip(codings) {
            let book = &books.transients[coding.transient_book];
            for band in 0..coding.first_shape {
                if side.allocation[band] > 0 {
                    side.transient[band] = book.read(r) as u8;
                }
            }
        }
    }
    for (side, coding) in sides.iter_mut().zip(codings) {
        let mut scales = ScaleReader::new(books, coding.scale_book);
        for band in 0..coding.first_shape {
            if side.allocation[band] > 0 {
                side.scales[band][0] = scales.read(r)?;
                if side.transient[band] > 0 {
                    side.scales[band][1] = scales.read(r)?;
                }
            }
        }
        for band in coding.first_shape..coding.bands {
            side.scales[band][0] = scales.read(r)?;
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
        for band in coding.bands..coding.joint_bands {
            sides[channel].joint_scales[band] = scales.read_joint(r)?;
        }
    }
    if r.overrun() { Err("a subframe ends early") } else { Ok(sides) }
}

/// Reads the bands whose samples are shapes from a list (table 5-29).
fn read_shapes(
    r: &mut BitReader,
    codings: &[Coding],
    sides: &[Side],
    channels: &mut [Bands],
    span: Span,
) {
    let place = HISTORY + span.start..HISTORY + span.start + 8 * span.blocks;
    for ((coding, side), channel) in codings.iter().zip(sides).zip(channels) {
        for band in coding.first_shape..coding.bands {
            let shape = &SHAPES[r.read(10) as usize];
            let scale = side.scales[band][0];
            for (out, &sample) in channel.samples[band][place.clone()].iter_mut().zip(shape) {
                *out = (scale * i32::from(sample) + 8) >> 4;
            }
        }
    }
}

/// Reads the samples of a subframe, and does the prediction (table 5-29).
fn read_samples(
    r: &mut BitReader,
    codings: &[Coding],
    sides: &[Side],
    channels: &mut [Bands],
    span: Span,
    manner: Manner,
) -> Result<(), Damage> {
    let books = &*BOOKS;
    let steps = if manner.is_fine { &FINE_STEPS } else { &STEPS };
    for block in 0..span.blocks {
        let place = HISTORY + span.start + 8 * block;
        for ((coding, side), channel) in codings.iter().zip(sides).zip(channels.iter_mut()) {
            for band in 0..coding.first_shape {
                let samples = &mut channel.samples[band];
                let allocation = usize::from(side.allocation[band]);
                if allocation == 0 {
                    // Bands above those that the channel has can still be
                    // coded, with nothing in them.
                    samples[place..place + 8].fill(0);
                    continue;
                }
                let transient = usize::from(side.transient[band]);
                let is_later = transient > 0 && block >= transient;
                let mut scale = side.scales[band][usize::from(is_later)];
                let numbers = match coding.select.get(allocation - 1) {
                    Some(&code) if code < CODES[allocation - 1] => {
                        scale = (scale * coding.adjust[allocation - 1]) >> 4;
                        let book = &books.samples[allocation - 1][usize::from(code)];
                        std::array::from_fn(|_| book.read(r))
                    }
                    _ => read_block(r, allocation)?,
                };
                let step = Step::new(steps[allocation], scale);
                scaled(&numbers, step, &mut samples[place..place + 8]);
            }
        }
        if (block + 1 == span.blocks || manner.checks_each_block) && r.read(16) != 0xffff {
            return Err("a check word is wrong");
        }
    }
    if r.overrun() {
        return Err("a subframe ends early");
    }
    Ok(())
}

/// Does the prediction, once all samples of a subframe are there, and puts
/// silence in bands that the channel does not have.
fn complete(codings: &[Coding], sides: &[Side], channels: &mut [Bands], span: Span) {
    let place = HISTORY + span.start..HISTORY + span.start + 8 * span.blocks;
    for ((coding, side), channel) in codings.iter().zip(sides).zip(channels.iter_mut()) {
        for (samples, &number) in channel.samples.iter_mut().zip(&side.predictor) {
            if let Ok(number) = usize::try_from(number) {
                predict(samples, &PREDICTORS[number], place.clone());
            }
        }
        for samples in &mut channel.samples[coding.bands..] {
            samples[place.clone()].fill(0);
        }
    }
}

/// Takes the bands that a channel shares with another one from there (clause
/// C.3.4). Prediction in the next frame sees them.
fn join(
    codings: &[Coding],
    sides: &[Side],
    before: &[&Bands],
    channels: &mut [Bands],
    span: Span,
) {
    let place = HISTORY + span.start..HISTORY + span.start + 8 * span.blocks;
    for (index, coding) in codings.iter().enumerate().filter(|(_, coding)| coding.joint > 0) {
        let (ours, here) = channels.split_at_mut(index);
        let mut sources = before.iter().copied().chain(ours.iter());
        let Some(source) = sources.nth(coding.joint - 1) else { continue };
        for band in coding.bands..coding.joint_bands {
            let scale = i64::from(sides[index].joint_scales[band]);
            let from = &source.samples[band][place.clone()];
            for (out, &sample) in here[0].samples[band][place.clone()].iter_mut().zip(from) {
                *out = shared(sample, scale);
            }
        }
    }
}

/// A sample of another channel, with the scale factor for it.
#[inline]
pub(super) fn shared(sample: i32, scale: i64) -> i32 {
    clip((i64::from(sample) * scale + (1 << 16)) >> 17)
}

/// Adds to each sample what the four before it make likely (clause C.3.3).
pub(super) fn predict(samples: &mut [i32], predictor: &[i16; 4], place: std::ops::Range<usize>) {
    for index in place {
        let sum: i64 = predictor
            .iter()
            .enumerate()
            .map(|(back, &factor)| i64::from(factor) * i64::from(samples[index - 1 - back]))
            .sum();
        samples[index] = clip(i64::from(samples[index]) + ((sum + (1 << 12)) >> 13));
    }
}

/// The nearest number that fits in 24 bits.
#[inline]
pub(super) fn clip(value: i64) -> i32 {
    value.clamp(-(1 << 23), (1 << 23) - 1) as i32
}
