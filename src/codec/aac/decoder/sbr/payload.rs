//! Reading the payload of spectral band replication, `sbr_extension_data()`
//! (ISO/IEC 14496-3, subpart 4, section 4.4.2.8): the header, the grid in time,
//! and the envelopes, noise floors and sines of one or two channels.
//!
//! Everything is read, and checked, before anything of the decoder's state
//! changes. So a damaged payload costs its own frame only.

use std::sync::OnceLock;

use super::super::bits::BitReader;
use super::bands::Tables;
use super::tables::{self, Words};
use super::{damaged, Error};

/// Envelopes in a frame.
pub(crate) const MAX_ENVELOPES: usize = 5;
/// Groups of bands in an envelope.
pub(crate) const MAX_GROUPS: usize = 48;
/// The largest value of a noise floor that its five bits can hold, for hardly any
/// noise. ISO's own samples have it. ffmpeg refuses such a frame.
const MOST_NOISE: u8 = 31;
/// Groups of bands in a noise floor.
pub(crate) const MAX_NOISE: usize = 5;

/// `sbr_header()`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    /// `bs_amp_res`: levels in steps of 3 dB instead of 1.5 dB.
    pub coarse: bool,
    pub start: u8,
    pub stop: u8,
    pub crossover: u8,
    pub scale: u8,
    pub alter: bool,
    pub noise_bands: u8,
    pub limiter_bands: u8,
    pub limiter_gains: u8,
    /// `bs_interpol_freq`: the level is measured in every band, not in groups.
    pub each_band: bool,
    /// `bs_smoothing_mode` 0: gains change over some slots.
    pub smooth: bool,
}

impl Header {
    fn read(r: &mut BitReader<'_>) -> Result<Header, Error> {
        let coarse = r.read_bit()?;
        let start = r.read(4)? as u8;
        let stop = r.read(4)? as u8;
        let crossover = r.read(3)? as u8;
        r.skip(2)?;
        let bands_follow = r.read_bit()?;
        let gains_follow = r.read_bit()?;
        let mut header = Header {
            coarse,
            start,
            stop,
            crossover,
            scale: 2,
            alter: true,
            noise_bands: 2,
            limiter_bands: 2,
            limiter_gains: 2,
            each_band: true,
            smooth: false,
        };
        if bands_follow {
            header.scale = r.read(2)? as u8;
            header.alter = r.read_bit()?;
            header.noise_bands = r.read(2)? as u8;
        }
        if gains_follow {
            header.limiter_bands = r.read(2)? as u8;
            header.limiter_gains = r.read(2)? as u8;
            header.each_band = r.read_bit()?;
            header.smooth = !r.read_bit()?;
        }
        Ok(header)
    }

    /// Whether the decoder starts anew when `self` follows `other`: the bands
    /// mean something else then.
    pub(crate) fn moves_bands(&self, other: &Header) -> bool {
        let bands = |h: &Header| (h.start, h.stop, h.crossover, h.scale, h.alter, h.noise_bands);
        bands(self) != bands(other)
    }
}

/// `sbr_grid()`: which slots the envelopes and noise floors cover. A slot of the
/// grid is two of the filter bank's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Grid {
    /// The start of every envelope, and the end of the last one.
    pub borders: Vec<u8>,
    /// Which envelopes have fine resolution.
    pub fine: Vec<bool>,
    /// The start of every noise floor, and the end of the last one.
    pub noise_borders: Vec<u8>,
    /// `l_A`: the envelope that starts with a transient. It can be the one after
    /// the last, which means the first one of the next frame.
    pub transient: Option<usize>,
    /// Whether a single envelope covers the frame, which has fine levels always.
    single: bool,
}

impl Grid {
    fn read(r: &mut BitReader<'_>, slots: u8) -> Result<Grid, Error> {
        let class = r.read(2)?;
        if class == 0 {
            let count = 1usize << r.read(2)?;
            let fine = r.read_bit()?;
            if count > 4 {
                return Err(damaged("SBR grid has too many envelopes"));
            }
            let width = (2 * slots / count as u8).div_ceil(2);
            let mut borders: Vec<u8> = (0..count as u8).map(|i| i * width).collect();
            borders.push(slots);
            return Grid::new(borders, vec![fine; count], count / 2, None, count == 1);
        }
        let (moved_start, moved_end) = (class & 2 != 0, class & 1 != 0);
        let mut start = 0;
        let mut end = slots;
        if moved_start {
            start = r.read(2)? as u8;
        }
        if moved_end {
            end += r.read(2)? as u8;
        }
        let from_start = if moved_start { r.read(2)? } else { 0 };
        let from_end = if moved_end { r.read(2)? } else { 0 };
        let mut borders = vec![start];
        for _ in 0..from_start {
            start += 2 * r.read(2)? as u8 + 2;
            borders.push(start);
        }
        let middle = borders.len();
        borders.push(end);
        for _ in 0..from_end {
            end = end.saturating_sub(2 * r.read(2)? as u8 + 2);
            borders.insert(middle, end);
        }
        let count = borders.len() - 1;
        if count > MAX_ENVELOPES {
            return Err(damaged("SBR grid has too many envelopes"));
        }
        let pointer = r.read((count + 1).next_power_of_two().ilog2())? as usize;
        if pointer > count + 1 {
            return Err(damaged("SBR grid points behind its envelopes"));
        }
        let mut fine = (0..count).map(|_| r.read_bit()).collect::<Result<Vec<bool>, Error>>()?;
        // The pointer counts from the side that has the borders.
        let (transient, middle) = if class == 2 {
            let middle = match pointer {
                0 => 1,
                1 => count.saturating_sub(1),
                _ => pointer - 1,
            };
            ((pointer > 1).then(|| pointer - 1), middle)
        } else {
            let middle = if pointer > 1 { count + 1 - pointer } else { count.saturating_sub(1) };
            ((pointer > 0).then(|| count + 1 - pointer), middle)
        };
        if class == 1 {
            fine.reverse();
        }
        Grid::new(borders, fine, middle, transient, false)
    }

    fn new(
        borders: Vec<u8>,
        fine: Vec<bool>,
        middle: usize,
        transient: Option<usize>,
        single: bool,
    ) -> Result<Grid, Error> {
        let count = fine.len();
        let noise_borders = match count {
            1 => borders.clone(),
            _ => vec![borders[0], borders[middle.min(count)], borders[count]],
        };
        let ascending = |list: &[u8]| list.windows(2).all(|pair| pair[0] < pair[1]);
        if !ascending(&borders) || !ascending(&noise_borders) {
            return Err(damaged("SBR grid goes back in time"));
        }
        Ok(Grid { borders, fine, noise_borders, transient, single })
    }

    pub(crate) fn envelopes(&self) -> usize {
        self.fine.len()
    }

    pub(crate) fn floors(&self) -> usize {
        self.noise_borders.len() - 1
    }
}

/// The levels of one envelope, as they are coded, and those of a noise floor.
/// The next ones can be coded as differences to them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Before {
    pub levels: [u8; MAX_GROUPS],
    pub fine: bool,
    pub noise: [u8; MAX_NOISE],
}

impl Before {
    pub(crate) const NONE: Before = Before {
        levels: [0; MAX_GROUPS],
        fine: true,
        noise: [0; MAX_NOISE],
    };
}

/// What a payload says about one channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChannelData {
    pub grid: Grid,
    /// `bs_invf_mode` of each noise band.
    pub filters: [u8; MAX_NOISE],
    /// Levels in steps of 3 dB.
    pub coarse: bool,
    pub levels: [[u8; MAX_GROUPS]; MAX_ENVELOPES],
    pub noise: [[u8; MAX_NOISE]; 2],
    /// Which groups of fine resolution have a sine in the middle.
    pub sines: [bool; MAX_GROUPS],
}

impl ChannelData {
    /// What the next payload's differences refer to.
    pub(crate) fn before(&self) -> Before {
        let last = self.grid.envelopes() - 1;
        Before {
            levels: self.levels[last],
            fine: self.grid.fine[last],
            noise: self.noise[self.grid.floors() - 1],
        }
    }
}

/// `sbr_extension_data()`
pub(crate) struct Payload {
    /// The first channel, and the second one of a pair.
    pub channels: Vec<ChannelData>,
    /// Whether the pair is coded as sum and balance.
    pub coupled: bool,
    /// Where data of the extension for parametric stereo starts, in bits from
    /// the start of the payload, and how many bits there are.
    pub stereo: Option<(usize, usize)>,
}

/// A book of differences: what the next [`Book::LOOK`] bits say, and the words
/// that are longer.
pub(crate) struct Book {
    /// The difference, and the length of its word, or 0 if that is longer.
    short: Vec<(i8, u8)>,
    long: Vec<(u8, u32, i8)>,
}

impl Book {
    const LOOK: u32 = 9;

    pub(crate) fn new(words: Words) -> Book {
        let mut book = Book { short: vec![(0, 0); 1 << Book::LOOK], long: Vec::new() };
        let middle = words.len() / 2;
        for (i, &(length, bits)) in words.iter().enumerate() {
            let difference = (i as isize - middle as isize) as i8;
            if u32::from(length) <= Book::LOOK {
                let free = Book::LOOK - u32::from(length);
                let first = (bits as usize) << free;
                book.short[first..first + (1 << free)].fill((difference, length));
            } else {
                book.long.push((length, bits, difference));
            }
        }
        book.long.sort_unstable();
        book
    }

    #[inline]
    pub(crate) fn read(&self, r: &mut BitReader<'_>) -> Result<i8, Error> {
        let window = r.window();
        let (difference, length) = self.short[(window >> (64 - Book::LOOK)) as usize];
        if length > 0 {
            r.skip(length.into())?;
            return Ok(difference);
        }
        for &(length, bits, difference) in &self.long {
            if window >> (64 - length) == u64::from(bits) {
                r.skip(length.into())?;
                return Ok(difference);
            }
        }
        // Every row of bits starts with a word.
        Err(damaged("SBR code is not in its book"))
    }
}

/// The books: `[balance][coarse][against the envelope before]`.
struct Books {
    levels: [[[Book; 2]; 2]; 2],
    /// `[balance][against the floor before]`
    noise: [[Book; 2]; 2],
}

fn books() -> &'static Books {
    static BOOKS: OnceLock<Books> = OnceLock::new();
    BOOKS.get_or_init(|| {
        let pair = |bands: Words, time: Words| [Book::new(bands), Book::new(time)];
        Books {
            levels: [
                [
                    pair(tables::LEVEL_BANDS_FINE, tables::LEVEL_TIME_FINE),
                    pair(tables::LEVEL_BANDS_COARSE, tables::LEVEL_TIME_COARSE),
                ],
                [
                    pair(tables::BALANCE_BANDS_FINE, tables::BALANCE_TIME_FINE),
                    pair(tables::BALANCE_BANDS_COARSE, tables::BALANCE_TIME_COARSE),
                ],
            ],
            // Across the bands, noise has the books of coarse levels.
            noise: [
                pair(tables::LEVEL_BANDS_COARSE, tables::NOISE_TIME),
                pair(tables::BALANCE_BANDS_COARSE, tables::NOISE_BALANCE_TIME),
            ],
        }
    })
}

/// Which way each envelope and noise floor is coded, `sbr_dtdf()`: against the one
/// before, or against the band below.
struct Directions {
    levels: [bool; MAX_ENVELOPES],
    noise: [bool; 2],
}

impl Directions {
    fn read(r: &mut BitReader<'_>, grid: &Grid) -> Result<Directions, Error> {
        let mut directions = Directions { levels: [false; MAX_ENVELOPES], noise: [false; 2] };
        for against_before in &mut directions.levels[..grid.envelopes()] {
            *against_before = r.read_bit()?;
        }
        for against_before in &mut directions.noise[..grid.floors()] {
            *against_before = r.read_bit()?;
        }
        Ok(directions)
    }
}

/// Adds a difference to a level. ffmpeg takes no others than 0 to `most` either.
fn moved(level: u8, difference: i8, step: i8, most: u8) -> Result<u8, Error> {
    let level = i16::from(level) + i16::from(difference) * i16::from(step);
    match u8::try_from(level) {
        Ok(level) if level <= most => Ok(level),
        _ => Err(damaged("SBR level is out of range")),
    }
}

/// `sbr_envelope()`
fn read_levels(
    r: &mut BitReader<'_>,
    channel: &mut ChannelData,
    directions: &Directions,
    balance: bool,
    tables: &Tables,
    before: &Before,
) -> Result<(), Error> {
    let coarse = channel.coarse;
    let books = &books().levels[usize::from(balance)][usize::from(coarse)];
    let step = if balance { 2 } else { 1 };
    let mut before = (before.levels, before.fine);
    for envelope in 0..channel.grid.envelopes() {
        let fine = channel.grid.fine[envelope];
        let groups = tables.groups(fine);
        let count = groups.len() - 1;
        let levels = &mut channel.levels[envelope];
        if directions.levels[envelope] {
            for (group, level) in levels[..count].iter_mut().enumerate() {
                // The group of the envelope before that this one lies in, or
                // starts with.
                let source = if before.1 == fine {
                    group
                } else {
                    let others = tables.groups(before.1);
                    let covers = others[1..].iter().position(|&end| end > groups[group]);
                    covers.unwrap_or(0)
                };
                *level = moved(before.0[source], books[1].read(r)?, step, 127)?;
            }
        } else {
            let bits = 7 - u32::from(coarse) - u32::from(balance);
            let mut level = r.read(bits)? as u8 * step as u8;
            levels[0] = level;
            for next in &mut levels[1..count] {
                level = moved(level, books[0].read(r)?, step, 127)?;
                *next = level;
            }
        }
        before = (*levels, fine);
    }
    Ok(())
}

/// `sbr_noise()`
fn read_noise(
    r: &mut BitReader<'_>,
    channel: &mut ChannelData,
    directions: &Directions,
    balance: bool,
    count: usize,
    before: &Before,
) -> Result<(), Error> {
    let books = &books().noise[usize::from(balance)];
    let step = if balance { 2 } else { 1 };
    let mut before = before.noise;
    for floor in 0..channel.grid.floors() {
        let noise = &mut channel.noise[floor];
        if directions.noise[floor] {
            for (level, before) in noise[..count].iter_mut().zip(before) {
                *level = moved(before, books[1].read(r)?, step, MOST_NOISE)?;
            }
        } else {
            let mut level = moved(0, r.read(5)? as i8, step, MOST_NOISE)?;
            noise[0] = level;
            for next in &mut noise[1..count] {
                level = moved(level, books[0].read(r)?, step, MOST_NOISE)?;
                *next = level;
            }
        }
        before = *noise;
    }
    Ok(())
}

/// The check over the `bits` bits from `r` on: `x^10 + x^9 + x^5 + x^4 + x + 1`.
pub(crate) fn checksum(mut r: BitReader<'_>, bits: usize) -> Result<u32, Error> {
    let mut rest = 0;
    for _ in 0..bits {
        let bit = u32::from(r.read_bit()?) ^ (rest >> 9);
        rest = (rest << 1 & 0x3ff) ^ if bit == 1 { 0x233 } else { 0 };
    }
    Ok(rest)
}

/// Reads the header at the start of a payload, if it has one. `r` is behind it
/// then.
pub(crate) fn read_header(r: &mut BitReader<'_>) -> Result<Option<Header>, Error> {
    Ok(if r.read_bit()? { Some(Header::read(r)?) } else { None })
}

fn read_filters(r: &mut BitReader<'_>, channel: &mut ChannelData, count: usize) -> Result<(), Error> {
    for mode in &mut channel.filters[..count] {
        *mode = r.read(2)? as u8;
    }
    Ok(())
}

fn read_sines(r: &mut BitReader<'_>, channel: &mut ChannelData, tables: &Tables) -> Result<(), Error> {
    if r.read_bit()? {
        for sine in &mut channel.sines[..tables.fine.len() - 1] {
            *sine = r.read_bit()?;
        }
    }
    Ok(())
}

impl Payload {
    /// `sbr_data()` of one channel or two, with a filter bank of `2 * slots` slots.
    pub(crate) fn read(
        r: &mut BitReader<'_>,
        header: &Header,
        tables: &Tables,
        before: &[Before],
        slots: u8,
    ) -> Result<Payload, Error> {
        let pair = before.len() == 2;
        if r.read_bit()? {
            // Reserved, for each channel.
            r.skip(4 * before.len())?;
        }
        let coupled = pair && r.read_bit()?;
        let new_channel = |grid: Grid| ChannelData {
            coarse: header.coarse && !grid.single,
            grid,
            filters: [0; MAX_NOISE],
            levels: [[0; MAX_GROUPS]; MAX_ENVELOPES],
            noise: [[0; MAX_NOISE]; 2],
            sines: [false; MAX_GROUPS],
        };
        let mut channels = vec![new_channel(Grid::read(r, slots)?)];
        if pair {
            let grid = if coupled { channels[0].grid.clone() } else { Grid::read(r, slots)? };
            channels.push(new_channel(grid));
        }
        let mut directions = Vec::with_capacity(2);
        for channel in &channels {
            directions.push(Directions::read(r, &channel.grid)?);
        }
        let floors = tables.noise.len() - 1;
        read_filters(r, &mut channels[0], floors)?;
        if coupled {
            channels[1].filters = channels[0].filters;
            // First all of the sum, then all of the balance.
            for (i, channel) in channels.iter_mut().enumerate() {
                read_levels(r, channel, &directions[i], i == 1, tables, &before[i])?;
                read_noise(r, channel, &directions[i], i == 1, floors, &before[i])?;
            }
        } else {
            for channel in &mut channels[1..] {
                read_filters(r, channel, floors)?;
            }
            for (i, channel) in channels.iter_mut().enumerate() {
                read_levels(r, channel, &directions[i], false, tables, &before[i])?;
            }
            for (i, channel) in channels.iter_mut().enumerate() {
                read_noise(r, channel, &directions[i], false, floors, &before[i])?;
            }
        }
        for channel in &mut channels {
            read_sines(r, channel, tables)?;
        }
        // Extended data. Only parametric stereo has been defined.
        let mut stereo = None;
        if r.read_bit()? {
            let mut bits = 8 * r.read(4)? as usize;
            if bits == 8 * 15 {
                bits += 8 * r.read(8)? as usize;
            }
            if bits > 7 {
                let id = r.read(2)?;
                if id == 2 && !pair {
                    stereo = Some((r.position(), bits - 2));
                }
                r.skip(bits - 2)?;
            } else {
                r.skip(bits)?;
            }
        }
        Ok(Payload { channels, coupled, stereo })
    }
}
