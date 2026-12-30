//! Writing a frame down: clause 4.3, with the mantissas of clause 7.2.13 and
//! the two checksums of clause 6.10.1.

use super::coupling::Coupling;
use super::mantissas::{Codes, Quantizers};
use super::exponents::Kind;
use super::part::Part;
use super::search::{self, Allocation, Choice, Search, LEAKS, MODEL};
use super::BLOCKS;
use crate::codec::ac3::bits::crc16;
use crate::codec::ac3::header::{BLOCK, SYNC_WORD};
use crate::codec::sound_coding::bits::BitWriter;

/// `bsid` of AC-3.
const VERSION: u32 = 8;
/// `cmixlev` and `surmixlev`: a mix for fewer speakers has the centre 4.5 dB
/// down, and the surround channels 6 dB. Most encoders do the same.
const CENTRE_LEVEL: u32 = 1;
const SURROUND_LEVEL: u32 = 1;
/// Bits in front of the first block that depend on nothing: the sync word, the
/// first checksum, and the codes for the sample rate and the length.
const SYNC_BITS: usize = 16 + 16 + 8;
/// `auxdatae`, `crcrsv` and the second checksum.
const END_BITS: usize = 1 + 1 + 16;
/// Most bytes a skip field can have.
const MOST_SKIPPED: usize = 511;

/// The first bin of the bands that can have a sum and a difference in place of
/// left and right (table 6.25).
const SUM_BANDS: [usize; 4] = [13, 25, 37, 61];

/// What all frames of a stream have in common.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stream {
    /// `fscod`.
    pub rate_code: u8,
    /// `acmod` and `lfeon`.
    pub channel_mode: u8,
    pub lfe: bool,
    /// `dialnorm`.
    pub dialogue_level: u8,
}

/// The length of a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Length {
    /// `frmsizecod`.
    pub code: u8,
    /// In words of 16 bits.
    pub words: usize,
}

impl Length {
    pub(super) fn bits(self) -> usize {
        16 * self.words
    }

    /// The words of the first part, which has a checksum of its own.
    fn first_part(self) -> usize {
        self.words / 2 + self.words / 8
    }
}

/// A frame whose parts are ready to be written.
pub(super) struct Frame<'a> {
    pub stream: &'a Stream,
    pub length: Length,
    /// What coupled channels share, if there are any, the channels with full
    /// bandwidth in the order of the frame, and the low frequency channel.
    pub parts: &'a [Part],
    /// Bands with a sum and a difference in place of left and right.
    pub sums: [bool; 4],
    pub coupling: Option<&'a Coupling>,
}

/// Bits of a frame that are there whatever the allocation is.
pub(super) struct SideBits {
    before: usize,
    blocks: [usize; BLOCKS],
}

impl SideBits {
    pub(super) fn total(&self) -> usize {
        self.before + self.blocks.iter().sum::<usize>() + END_BITS
    }
}

/// Bytes that are to be skipped in each block, so that no part of the frame is
/// longer than it may be.
type Skipped = [usize; BLOCKS];

/// What a frame's length and its side information leave room for.
pub(super) struct Limits {
    length: Length,
    side: SideBits,
}

impl Limits {
    pub(super) fn new(length: Length, side: SideBits) -> Limits {
        Limits { length, side }
    }

    /// Where to skip how many bytes so that the frame keeps the limits of
    /// clause 4.5, if that is possible: the first two blocks end within the
    /// first five eighths, and the last block's mantissas and what is left at
    /// the end begin after them.
    pub(super) fn arrange(&self, mantissas: &[usize; BLOCKS], changes: usize) -> Option<Skipped> {
        let side = &self.side;
        let first_part = 16 * self.length.first_part();
        let start = side.before + side.blocks[0] + side.blocks[1] + mantissas[0] + mantissas[1] + changes;
        let used = side.total() + mantissas.iter().sum::<usize>() + changes;
        if used > self.length.bits() || start > first_part {
            return None;
        }
        let mut skipped = [0; BLOCKS];
        // The last block's mantissas, what is unused, and the end.
        let late = self.length.bits() - (used - mantissas[BLOCKS - 1] - END_BITS);
        let mut too_many = late.saturating_sub(self.length.bits() - first_part);
        for (n, skipped) in skipped.iter_mut().enumerate().rev() {
            if too_many == 0 {
                break;
            }
            // A skip field takes 9 bits by itself.
            let room = if n < 2 { first_part.saturating_sub(start) / (2 - n) } else { usize::MAX };
            let bytes = too_many.saturating_sub(9).div_ceil(8).clamp(1, MOST_SKIPPED).min(room.saturating_sub(9) / 8);
            if bytes > 0 {
                *skipped = bytes;
                too_many = too_many.saturating_sub(9 + 8 * bytes);
            }
        }
        // What was skipped must fit into what was unused.
        let extra: usize = skipped.iter().filter(|&&bytes| bytes > 0).map(|bytes| 9 + 8 * bytes).sum();
        (too_many == 0 && used + extra <= self.length.bits()).then_some(skipped)
    }
}

impl Frame<'_> {
    fn full(&self) -> &[Part] {
        &self.parts[usize::from(self.coupling.is_some())..self.parts.len() - usize::from(self.stream.lfe)]
    }

    fn is_coupled(&self, channel: usize) -> bool {
        self.coupling.is_some_and(|coupling| coupling.members[channel])
    }

    /// Who is coupled, where, and how loud each channel is there.
    fn write_coupling(&self, n: usize, w: &mut BitWriter) {
        let first = n == 0;
        w.put(first.into(), 1); // cplstre
        if first {
            w.put(self.coupling.is_some().into(), 1); // cplinu
        }
        let Some(coupling) = self.coupling else { return };
        let members = &coupling.members[..self.full().len()];
        let signs = coupling.signs().filter(|_| self.stream.channel_mode == 2);
        if first {
            members.iter().for_each(|&coupled| w.put(coupled.into(), 1));
            if self.stream.channel_mode == 2 {
                w.put(signs.is_some().into(), 1); // phsflginu
            }
            let bands = coupling.sub_bands();
            w.put(bands.start as u32, 4);
            w.put(bands.end as u32 - 3, 4);
            bands.skip(1).for_each(|band| w.put(Coupling::is_joined(band).into(), 1));
        }
        let news = coupling.news[n];
        for (coordinates, _) in coupling.coordinates[n].iter().zip(members).filter(|(_, &coupled)| coupled) {
            w.put(news.into(), 1); // cplcoe
            if news {
                w.put(coordinates.master.into(), 2);
                for (exponent, mantissa) in &coordinates.codes[..coupling.count()] {
                    w.put((*exponent).into(), 4);
                    w.put((*mantissa).into(), 4);
                }
            }
        }
        if let (true, Some(signs)) = (news, signs) {
            signs.iter().for_each(|&flipped| w.put(flipped.into(), 1));
        }
    }

    /// Bit stream information, clause 4.3.2.
    fn write_information(&self, w: &mut BitWriter) {
        let mode = self.stream.channel_mode;
        w.put(VERSION, 5);
        w.put(0, 3); // bsmod: a complete main programme.
        w.put(mode.into(), 3);
        if mode & 1 != 0 && mode != 1 {
            w.put(CENTRE_LEVEL, 2);
        }
        if mode & 4 != 0 {
            w.put(SURROUND_LEVEL, 2);
        }
        if mode == 2 {
            w.put(0, 2); // dsurmod: not indicated.
        }
        w.put(self.stream.lfe.into(), 1);
        w.put(self.stream.dialogue_level.into(), 5);
        w.put(0, 3); // compre, langcode, audprodie
        w.put(0, 1); // copyrightb
        w.put(1, 1); // origbs: an original bit stream.
        w.put(0, 3); // timecod1e, timecod2e, addbsie
    }

    /// Everything of a block in front of its mantissas, clause 4.3.3.
    fn write_side(&self, n: usize, allocation: Option<&Allocation>, skipped: usize, w: &mut BitWriter) {
        let first = n == 0;
        let full = self.full();
        for part in full {
            w.put(part.short[n].into(), 1);
        }
        full.iter().for_each(|_| w.put(0, 1)); // dithflag
        w.put(0, 1); // dynrnge
        self.write_coupling(n, w);
        if self.stream.channel_mode == 2 {
            w.put(first.into(), 1); // rematstr
            if first {
                // Only for bands below what is coupled.
                let end = full[0].kind.bins().end;
                let sums = self.sums.iter().zip(SUM_BANDS).filter(|(_, start)| *start < end);
                sums.for_each(|(&sum, _)| w.put(sum.into(), 1));
            }
        }

        let new_set = |part: &'_ Part| part.sets().iter().position(|set| set.run.blocks.start == n);
        for part in self.parts {
            let strategy = new_set(part).map_or(0, |set| part.sets()[set].run.strategy);
            w.put(strategy.into(), if part.kind == Kind::Low { 1 } else { 2 });
        }
        for (c, part) in full.iter().enumerate() {
            if new_set(part).is_some() && !self.is_coupled(c) {
                w.put(((part.kind.bins().end - 73) / 3) as u32, 6); // chbwcod
            }
        }
        for part in self.parts {
            let Some(set) = new_set(part) else { continue };
            let words = &part.sets()[set].words;
            w.put(words.first.into(), 4);
            words.groups.iter().for_each(|&word| w.put(word.into(), 7));
            if let Kind::Full(_) = part.kind {
                w.put(0, 2); // gainrng
            }
        }

        w.put(first.into(), 1); // baie
        if first {
            for (code, bits) in MODEL.into_iter().zip([2, 2, 2, 2, 3]) {
                w.put(code, bits);
            }
        }
        w.put(first.into(), 1); // snroffste
        if first {
            w.put(allocation.map_or(0, |a| a.coarse), 6);
            for i in 0..self.parts.len() {
                let choice = allocation.map(|a| &a.choices[i]);
                w.put(choice.map_or(0, |c| c.fine), 4);
                w.put(choice.map_or(0, |c| c.gain.into()), 3);
            }
        }
        if self.coupling.is_some() {
            w.put(first.into(), 1); // cplleake
            if first {
                LEAKS.iter().for_each(|&leak| w.put(leak.into(), 3));
            }
        }
        let changed = |choice: &Choice| !choice.changes.is_empty();
        let choices = allocation.filter(|a| first && a.choices.iter().any(changed));
        w.put(choices.is_some().into(), 1); // deltbaie
        if let Some(allocation) = choices {
            // All but the low frequency channel.
            let choices = &allocation.choices[..self.parts.len() - usize::from(self.stream.lfe)];
            for choice in choices {
                w.put(if changed(choice) { 1 } else { 2 }, 2);
            }
            for choice in choices.iter().filter(|c| changed(c)) {
                w.put(choice.changes.len() as u32 - 1, 3);
                let mut end = 0;
                for change in &choice.changes {
                    w.put(u32::from(change.first) - end, 5);
                    w.put(change.count.into(), 4);
                    w.put(change.code(), 3);
                    end = u32::from(change.first + change.count);
                }
            }
        }
        w.put((skipped > 0).into(), 1); // skiple
        if skipped > 0 {
            w.put(skipped as u32, 9);
            (0..skipped).for_each(|_| w.put(0, 8));
        }
    }

    /// The bits of everything but mantissas and changes of the mask.
    pub(super) fn side_bits(&self) -> SideBits {
        let mut w = BitWriter::new();
        self.write_information(&mut w);
        let before = SYNC_BITS + w.bit_length();
        let mut last = w.bit_length();
        let blocks = std::array::from_fn(|n| {
            self.write_side(n, None, 0, &mut w);
            let bits = w.bit_length() - last;
            last += bits;
            bits
        });
        SideBits { before, blocks }
    }

    /// The bytes of the frame.
    pub(super) fn write(&self, search: &Search, allocation: &Allocation, limits: &Limits) -> Vec<u8> {
        let counted = search.count(self.parts, allocation);
        let changes = search::change_bits(self.parts, &allocation.choices);
        let skipped = limits.arrange(&counted, changes).unwrap_or([0; BLOCKS]);
        let mut w = BitWriter::new();
        w.put(u32::from(u16::from_be_bytes(SYNC_WORD)), 16);
        w.put(0, 16); // The first checksum comes last.
        w.put(self.stream.rate_code.into(), 2);
        w.put(self.length.code.into(), 6);
        self.write_information(&mut w);
        let quantizers: Vec<Vec<Quantizers>> = self
            .parts
            .iter()
            .zip(&allocation.choices)
            .map(|(part, choice)| {
                let quantizers = |set| {
                    let mut quantizers = [0; BLOCK];
                    search.quantizers(part, set, allocation, choice, &mut quantizers);
                    Quantizers::new(&quantizers, &set.exponents, part.kind.bins())
                };
                part.sets().iter().map(quantizers).collect()
            })
            .collect();
        // What is shared comes right after the first channel in it.
        let mut order: Vec<usize> = (0..self.parts.len()).collect();
        if let Some(coupling) = self.coupling {
            let first = coupling.members.iter().position(|&coupled| coupled).unwrap_or(0);
            order[..first + 2].rotate_left(1);
        }
        let mut codes = Codes::new();
        for (n, skipped) in skipped.into_iter().enumerate() {
            self.write_side(n, Some(allocation), skipped, &mut w);
            codes.start();
            for &i in &order {
                let part = &self.parts[i];
                let set = part.sets().iter().position(|set| set.run.blocks.contains(&n)).unwrap_or(0);
                codes.add(&part.spectra[n], &quantizers[i][set]);
            }
            codes.write(&mut w);
        }
        let unused = (self.length.bits() - END_BITS).saturating_sub(w.bit_length());
        debug_assert_eq!(w.bit_length() + unused + END_BITS, self.length.bits());
        (0..unused / 32).for_each(|_| w.put(0, 32));
        w.put(0, (unused % 32) as u32);
        w.put(0, 2); // auxdatae, crcrsv
        w.put(0, 16);
        let mut bytes = w.finish();
        bytes.truncate(2 * self.length.words);
        seal(&mut bytes, 2 * self.length.first_part());
        bytes
    }
}

/// Puts both checksums into a frame. The first is for `first` bytes.
fn seal(bytes: &mut [u8], first: usize) {
    // It stands in front of what it is for, which has to come to zero with it:
    // so it is the sum of the rest, taken back over all of its bits.
    let rest = crc16(&bytes[4..first]);
    let sum = times(rest, power_of_x(-(8 * (first as i32 - 4) + 16)));
    bytes[2..4].copy_from_slice(&sum.to_be_bytes());
    let end = bytes.len() - 2;
    // Over the first part the second is zero by now, so it starts after that.
    let mut sum = crc16(&bytes[first..end]);
    if sum.to_be_bytes() == SYNC_WORD {
        // `crcrsv` is there to keep a second sync word out.
        bytes[end - 1] ^= 1;
        sum = crc16(&bytes[first..end]);
    }
    bytes[end..].copy_from_slice(&sum.to_be_bytes());
}

/// The product of two remainders by the generator of the checksums.
fn times(a: u16, b: u16) -> u16 {
    let mut product = 0u16;
    for bit in (0..16).rev() {
        let carry = product & 0x8000 != 0;
        product <<= 1;
        if carry {
            product ^= 0x8005;
        }
        if b >> bit & 1 == 1 {
            product ^= a;
        }
    }
    product
}

/// The remainder of a power of x. Its powers repeat after 2^15 - 1, so there
/// are negative ones too.
fn power_of_x(exponent: i32) -> u16 {
    let mut rest = exponent.rem_euclid((1 << 15) - 1);
    let (mut power, mut square) = (1, 2);
    while rest > 0 {
        if rest & 1 == 1 {
            power = times(power, square);
        }
        square = times(square, square);
        rest >>= 1;
    }
    power
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_x_have_inverses() {
        for exponent in [0, 1, 15, 16, 17, 400, 12345] {
            assert_eq!(times(power_of_x(exponent), power_of_x(-exponent)), 1, "{exponent}");
        }
        assert_eq!(power_of_x(16), 0x8005);
    }

    #[test]
    fn a_checksum_never_looks_like_the_start_of_a_frame() {
        let mut avoided = 0;
        for n in 0..=u16::MAX {
            let mut frame = [0x5a; 32];
            frame[..2].copy_from_slice(&SYNC_WORD);
            frame[24..26].copy_from_slice(&n.to_be_bytes());
            let last = frame[29];
            seal(&mut frame, 20);
            assert_eq!((crc16(&frame[2..20]), crc16(&frame[2..])), (0, 0), "{n}");
            assert_ne!(frame[30..], SYNC_WORD, "{n}");
            avoided += usize::from(frame[29] != last);
        }
        assert_eq!(avoided, 1);
    }
}
