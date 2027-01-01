//! The three packets in front of the pictures (section 6), and the start of each
//! picture (7.1).

use std::ops::Range;

use super::bits::Bits;
use super::tables::{is_negative, Token, LEAST_QUANTISERS, TOKENS, ZIGZAG};
use crate::codec::vorbis::{join_headers, split_headers};
use crate::media::{Colour, PixelAspect};
use crate::Error;

/// What the three packets start with, behind their first byte.
const NAME: &[u8; 6] = b"theora";
/// The first bytes of the three, in the order they come in.
const KINDS: Range<u8> = 0x80..0x83;

/// Pictures larger than this are not decoded: damage can ask for much memory.
const MOST_MACROBLOCKS: usize = 1 << 20;

/// Which of the three packets this is, counted from 0. `None` for pictures.
pub fn header_number(packet: &[u8]) -> Option<usize> {
    let (kind, rest) = packet.split_first()?;
    (KINDS.contains(kind) && rest.starts_with(NAME)).then(|| usize::from(kind - KINDS.start))
}

/// Whether a packet is a picture that needs no other. `None` for a header.
pub fn is_key_frame(packet: &[u8]) -> Option<bool> {
    match packet.first() {
        Some(first) if first & 0x80 != 0 => None,
        Some(first) => Some(first & 0x40 == 0),
        // The last picture once more.
        None => Some(false),
    }
}

/// Whether a packet is one of the headers, and no picture.
pub fn is_setup(packet: &[u8]) -> bool {
    is_key_frame(packet).is_none()
}

/// The identification header (6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    /// The version's last part. Before 1, positions in Ogg count otherwise.
    pub revision: u8,
    /// The size of coded pictures in macroblocks.
    pub columns: usize,
    pub rows: usize,
    /// The part that is shown, and what is left of it and *below* it.
    pub width: usize,
    pub height: usize,
    pub left: usize,
    pub below: usize,
    /// Pictures per second as a fraction.
    pub frame_rate: (u32, u32),
    /// `None` if it is not known.
    pub pixel_aspect: Option<PixelAspect>,
    pub colour_space: u8,
    /// Bits per second, 0 if it is not known.
    pub bitrate: u32,
    pub quality: u8,
    /// How many of the low bits of a position in Ogg count the pictures since
    /// the last key frame.
    pub position_shift: u32,
    /// How often chroma halves the width and the height.
    pub chroma_shifts: (u32, u32),
}

impl Info {
    pub fn parse(packet: &[u8]) -> Result<Info, Error> {
        if header_number(packet) != Some(0) {
            return Err(damaged("the first header is not there"));
        }
        let mut bits = Bits::new(&packet[7..]);
        let (major, minor, revision) = (bits.read(8), bits.read(8), bits.read(8));
        if (major, minor) != (3, 2) {
            return Err(Error::Decode(format!("Theora of version {major}.{minor} can't be decoded")));
        }
        let (columns, rows) = (bits.read(16) as usize, bits.read(16) as usize);
        let (width, height) = (bits.read(24) as usize, bits.read(24) as usize);
        let (left, below) = (bits.read(8) as usize, bits.read(8) as usize);
        let frame_rate = (bits.read(32), bits.read(32));
        let pixels = (bits.read(24), bits.read(24));
        let colour_space = bits.read(8) as u8;
        let bitrate = bits.read(24);
        let quality = bits.read(6) as u8;
        let position_shift = bits.read(5);
        let format = bits.read(2);
        let reserved = bits.read(3);
        if bits.missing() > 0 {
            return Err(damaged("the first header is too short"));
        }
        if columns * rows == 0 || width * height == 0 || left + width > 16 * columns || below + height > 16 * rows {
            return Err(damaged("the size of the pictures makes no sense"));
        }
        if columns * rows > MOST_MACROBLOCKS {
            return Err(Error::Decode(format!("Theora pictures of {width}x{height} can't be decoded")));
        }
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return Err(damaged("the frame rate makes no sense"));
        }
        let chroma_shifts = match format {
            0 => (1, 1),
            2 => (1, 0),
            3 => (0, 0),
            _ => return Err(damaged("an unknown kind of chroma")),
        };
        if reserved != 0 {
            return Err(damaged("something of a later version"));
        }
        Ok(Info {
            revision: revision as u8,
            columns,
            rows,
            width,
            height,
            left,
            below,
            frame_rate,
            pixel_aspect: PixelAspect::new(pixels.0.into(), pixels.1.into()),
            colour_space,
            bitrate,
            quality,
            position_shift,
            chroma_shifts,
        })
    }

    /// Whether positions in Ogg have the number of a picture counted from 0. Later
    /// ones have that of the pictures up to there.
    pub fn counts_from_0(&self) -> bool {
        self.revision == 0
    }

    /// What the samples mean, as far as the stream says so (4.3).
    pub fn colour(&self) -> Colour {
        let (primaries, matrix) = match self.colour_space {
            1 => (4, 5),
            2 => (5, 5),
            _ => return Colour::default(),
        };
        // Both use the curve of BT.709 for the way in, which BT.601 has too.
        Colour { primaries, transfer: 1, matrix, full_range: None }
    }
}

/// The weights of the coefficients of a kind of blocks at one level, by their
/// numbers in zigzag order.
pub type Weights = [u16; 64];

/// The setup header (6.4): everything that is adapted to a stream.
#[derive(Debug)]
pub struct Setup {
    /// How far the loop filter goes, by level.
    pub limits: [u8; 64],
    /// By whether there is a reference, by plane and level.
    quantisers: Vec<Weights>,
    pub codes: Vec<CodeTable>,
}

impl Setup {
    pub fn parse(packet: &[u8]) -> Result<Setup, Error> {
        if header_number(packet) != Some(2) {
            return Err(damaged("the setup header is not there"));
        }
        let mut bits = Bits::new(&packet[7..]);
        let size = bits.read(3);
        let limits = std::array::from_fn(|_| bits.read(size) as u8);
        // An encoder from before the specification was done took a size of 64 for
        // possible. That makes a bit more in front of some numbers.
        let (quantisers, codes) =
            read_rest(bits.clone(), 62).or_else(|error| read_rest(bits, 63).map_err(|_| error))?;
        Ok(Setup { limits, quantisers, codes })
    }

    #[inline]
    pub fn weights(&self, has_reference: bool, plane: usize, level: u8) -> &Weights {
        &self.quantisers[(usize::from(has_reference) * 3 + plane) * 64 + usize::from(level & 63)]
    }
}

/// The quantisers and the codes. `largest` is the most that the first size of a
/// range can say, which counts from 0. It decides how many bits a size has.
fn read_rest(mut bits: Bits, largest: usize) -> Result<(Vec<Weights>, Vec<CodeTable>), Error> {
    let quantisers = read_quantisers(&mut bits, largest)?;
    let codes = (0..80).map(|_| CodeTable::read(&mut bits)).collect::<Result<_, _>>()?;
    if bits.missing() > 0 {
        return Err(damaged("the setup header is too short"));
    }
    Ok((quantisers, codes))
}

/// How many bits a number up to `most` needs.
fn bits_for(most: usize) -> u32 {
    usize::BITS - most.leading_zeros()
}

/// Sections 6.4.2 and 6.4.3. For `largest` see [`read_rest`].
fn read_quantisers(bits: &mut Bits, largest: usize) -> Result<Vec<Weights>, Error> {
    let mut scales = || -> [u32; 64] {
        let size = bits.read(4) + 1;
        std::array::from_fn(|_| bits.read(size))
    };
    let (ac_scales, dc_scales) = (scales(), scales());
    let count = bits.read(9) as usize + 1;
    if count > 384 {
        return Err(damaged("too many matrices"));
    }
    let matrices: Vec<[u32; 64]> = (0..count).map(|_| std::array::from_fn(|_| bits.read(8))).collect();
    // For each kind of blocks the levels that have a matrix of their own, with
    // its number.
    let mut kinds: Vec<Vec<(usize, usize)>> = Vec::new();
    for kind in 0..6 {
        if kind > 0 && !bits.flag() {
            // As the same plane without a reference, or as the kind before.
            let from = if kind >= 3 && bits.flag() { kind - 3 } else { kind - 1 };
            kinds.push(kinds[from].clone());
            continue;
        }
        let mut stops = Vec::new();
        let mut level = 0;
        loop {
            let matrix = bits.read(bits_for(count - 1)) as usize;
            if matrix >= count {
                return Err(damaged("a matrix that is not there"));
            }
            stops.push((level, matrix));
            if level >= 63 {
                break;
            }
            level += bits.read(bits_for(largest - level)) as usize + 1;
        }
        if level > 63 {
            return Err(damaged("too many levels"));
        }
        kinds.push(stops);
    }
    let mut weights = Vec::with_capacity(6 * 64);
    for (kind, stops) in kinds.iter().enumerate() {
        for pair in stops.windows(2) {
            let [(start, first), (end, second)] = [pair[0], pair[1]];
            let size = (end - start) as u32;
            // The last level is not the start of another range.
            for level in start..end + usize::from(end == 63) {
                let (before, after) = ((level - start) as u32, (end - level) as u32);
                weights.push(std::array::from_fn(|number| {
                    let place = usize::from(ZIGZAG[number]);
                    let sum = 2 * after * matrices[first][place] + 2 * before * matrices[second][place];
                    let base = (sum + size) / (2 * size);
                    let scale = if number == 0 { dc_scales[level] } else { ac_scales[level] };
                    let least = LEAST_QUANTISERS[kind / 3][usize::from(number > 0)];
                    (scale * base / 100 * 4).min(4096).max(least.into()) as u16
                }));
            }
        }
    }
    Ok(weights)
}

/// How many bits the first look at a code takes.
const LOOK: u32 = 9;

/// What is behind the next bits. The number of bits it takes is in the lowest
/// five. Then come [`Entry::END`], [`Entry::ZEROS`] and [`Entry::MORE`], from bit 8
/// the zeros in front of the value, and from bit 16 the value itself, or how
/// many blocks end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entry(pub u32);

impl Entry {
    /// Blocks end here, as many as the value says.
    pub const END: u32 = 1 << 5;
    /// There are only zeros, the last of which is taken for the value.
    pub const ZEROS: u32 = 1 << 6;
    /// Not all of it was in the bits that were looked at. The value is the way on
    /// through the tree of the code, see [`CodeTable::forks`].
    pub const MORE: u32 = 1 << 7;

    /// `length` is that of the code with the bits behind it.
    fn new(token: usize, extra: u32, length: u32) -> Entry {
        let (kind, zeros, value) = match TOKENS[token] {
            Token::End { least, .. } => (Entry::END, 0, (least + extra) as i32),
            Token::Zeros { .. } => (Entry::ZEROS, extra, 0),
            Token::Value { zeros, zero_bits, size, size_bits, signed } => {
                let sign = if signed { extra >> (size_bits + zero_bits) & 1 == 1 } else { is_negative(token) };
                let size = size + (extra >> zero_bits & ((1 << size_bits) - 1));
                let zeros = zeros + (extra & ((1 << zero_bits) - 1));
                (0, zeros, if sign { -(size as i32) } else { size as i32 })
            }
        };
        Entry((value as u32) << 16 | zeros << 8 | kind | length & 31)
    }

    #[inline(always)]
    pub fn length(self) -> u32 {
        self.0 & 31
    }

    #[inline(always)]
    pub fn has(self, flag: u32) -> bool {
        self.0 & flag != 0
    }

    #[inline(always)]
    pub fn zeros(self) -> usize {
        (self.0 >> 8 & 63) as usize
    }

    #[inline(always)]
    pub fn value(self) -> i16 {
        (self.0 >> 16) as i16
    }
}

/// A code for tokens (6.4.4).
#[derive(Debug)]
pub struct CodeTable {
    /// By the next [`LOOK`] bits.
    entries: Box<[Entry; 1 << LOOK]>,
    /// For each fork the two ways on: a token below 32, or 32 and the number of
    /// another fork.
    forks: Vec<[u16; 2]>,
}

/// Where the numbers of forks start.
const FORK: u16 = 32;

impl CodeTable {
    fn read(bits: &mut Bits) -> Result<CodeTable, Error> {
        let mut forks = Vec::new();
        let mut leaves = 0;
        let root = read_branch(bits, 0, &mut forks, &mut leaves)?;
        let mut entries = Box::new([Entry::default(); 1 << LOOK]);
        fill(&mut entries[..], root, 0, &forks);
        Ok(CodeTable { entries, forks })
    }

    /// The next token with the bits that belong to it.
    #[inline(always)]
    pub fn next(&self, bits: &mut Bits) -> Entry {
        bits.fill();
        let entry = self.entries[bits.peek(LOOK) as usize];
        bits.skip(entry.length());
        if entry.has(Entry::MORE) { self.finish(bits, entry) } else { entry }
    }

    #[inline(never)]
    fn finish(&self, bits: &mut Bits, entry: Entry) -> Entry {
        let mut way = (entry.0 >> 16) as u16;
        while way >= FORK {
            way = self.forks[usize::from(way - FORK)][bits.read(1) as usize];
        }
        let token = usize::from(way);
        Entry::new(token, bits.read(TOKENS[token].extra_bits()), 0)
    }
}

/// Reads a branch of the tree of a code and returns the way to it.
fn read_branch(bits: &mut Bits, depth: u32, forks: &mut Vec<[u16; 2]>, leaves: &mut u32) -> Result<u16, Error> {
    if bits.flag() {
        *leaves += 1;
        if *leaves > 32 {
            return Err(damaged("a code for more than 32 tokens"));
        }
        return Ok(bits.read(5) as u16);
    }
    if depth == 32 || bits.missing() > 0 {
        return Err(damaged("a code that is too long"));
    }
    let number = forks.len();
    forks.push([0; 2]);
    for way in 0..2 {
        forks[number][way] = read_branch(bits, depth + 1, forks, leaves)?;
    }
    Ok(FORK + number as u16)
}

/// Fills in what follows from being at `way` after `length` bits.
fn fill(entries: &mut [Entry], way: u16, length: u32, forks: &[[u16; 2]]) {
    if way >= FORK {
        if entries.len() == 1 {
            entries[0] = Entry(u32::from(way) << 16 | Entry::MORE | length);
            return;
        }
        let (zero, one) = entries.split_at_mut(entries.len() / 2);
        let [first, second] = forks[usize::from(way - FORK)];
        fill(zero, first, length + 1, forks);
        fill(one, second, length + 1, forks);
        return;
    }
    let token = usize::from(way);
    let extra_bits = TOKENS[token].extra_bits();
    let left = entries.len().trailing_zeros();
    if extra_bits > left {
        entries.fill(Entry(u32::from(way) << 16 | Entry::MORE | length));
        return;
    }
    for (number, entry) in entries.iter_mut().enumerate() {
        *entry = Entry::new(token, (number >> (left - extra_bits)) as u32, length + extra_bits);
    }
}

/// The two headers that decoding needs.
#[derive(Debug)]
pub struct Headers {
    pub info: Info,
    pub setup: Setup,
}

impl Headers {
    /// From the three packets one behind the other, as Matroska has them: see
    /// [`split_headers`].
    pub fn from_setup_data(data: &[u8]) -> Result<Headers, Error> {
        let packets = split_headers(data).ok_or_else(|| damaged("the headers are not whole"))?;
        Self::parse(packets)
    }

    pub fn parse([info, _, setup]: [&[u8]; 3]) -> Result<Headers, Error> {
        Ok(Headers { info: Info::parse(info)?, setup: Setup::parse(setup)? })
    }
}

/// The three packets in one piece, for [`Track::extra_data`](crate::media::Track).
pub fn setup_data(packets: [&[u8]; 3]) -> Vec<u8> {
    join_headers(packets)
}

/// The start of a picture (7.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub is_key: bool,
    /// The levels of quantisers in use. DC and the loop filter go by the first.
    pub levels: [u8; 3],
    pub level_count: usize,
}

impl FrameHeader {
    pub fn read(bits: &mut Bits) -> Result<FrameHeader, Error> {
        if bits.flag() {
            return Err(damaged("a packet that is not a picture"));
        }
        let is_key = !bits.flag();
        let mut levels = [0; 3];
        let mut level_count = 0;
        loop {
            levels[level_count] = bits.read(6) as u8;
            level_count += 1;
            if level_count == 3 || !bits.flag() {
                break;
            }
        }
        if is_key && bits.read(3) != 0 {
            return Err(damaged("a picture of a later version"));
        }
        Ok(FrameHeader { is_key, levels, level_count })
    }
}

pub(super) fn damaged(what: &str) -> Error {
    Error::Decode(format!("damaged Theora: {what}"))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A stream of 32 by 16 samples.
    pub fn info() -> Info {
        Info {
            revision: 1,
            columns: 2,
            rows: 1,
            width: 32,
            height: 16,
            left: 0,
            below: 0,
            frame_rate: (25, 1),
            pixel_aspect: None,
            colour_space: 0,
            bitrate: 0,
            quality: 0,
            position_shift: 6,
            chroma_shifts: (1, 1),
        }
    }
}
