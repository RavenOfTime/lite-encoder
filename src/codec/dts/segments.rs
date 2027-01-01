//! The numbers of a lossless frame, segment by segment (clause 8.5.2).

use super::bits::{crc16, BitReader};
use super::channels::Damage;
use super::lossless::{signed, Band, Set};

/// How the numbers of a channel in a segment are coded.
#[derive(Debug, Clone, Copy, Default)]
struct Coding {
    is_rice: bool,
    /// Bits of the numbers that stand apart from the others, or 0 if none do.
    apart: u32,
    /// How many samples come first that the adaptive prediction starts with,
    /// and their bits.
    first: usize,
    first_bits: u32,
    bits: u32,
}

/// The last band's coding, which the next segment can have too.
#[derive(Debug, Clone, Default)]
pub(super) struct Codings {
    all: Vec<Coding>,
}

/// What the filter that puts two bands together starts with, for each channel.
pub(super) const HISTORY: usize = 7;

/// Where to put the numbers of a segment.
pub(super) struct Out<'a> {
    /// By channel, all samples of the frame.
    pub(super) high: &'a mut [Vec<i32>],
    /// The low bits, if they are apart.
    pub(super) low: &'a mut [Vec<i32>],
    pub(super) history: &'a mut [[i32; HISTORY]],
}

/// A number that is coded as so many zeros as it is large, and a one.
#[inline]
fn unary(r: &mut BitReader) -> Result<u32, Damage> {
    let mut count = 0;
    loop {
        // Of these bits 57 are from the data.
        let zeros = r.window().leading_zeros();
        if zeros < 57 {
            r.skip(zeros as usize + 1);
            return Ok(count + zeros);
        }
        if r.overrun() {
            return Err("a number of a lossless segment has no end");
        }
        r.skip(57);
        count += 57;
    }
}

/// Reads numbers of a fixed size.
fn read_linear(r: &mut BitReader, bits: u32, out: &mut [i32]) {
    if bits == 0 {
        out.fill(0);
        return;
    }
    out.iter_mut().for_each(|out| *out = signed(r.read(bits)));
}

/// Reads numbers with a part whose size is their own, and one of `bits` bits.
fn read_rice(r: &mut BitReader, bits: u32, out: &mut [i32]) -> Result<(), Damage> {
    for out in out {
        let window = r.window();
        let zeros = window.leading_zeros();
        // Nearly all are short enough for one look.
        let number = if zeros + 1 + bits <= 57 {
            r.skip((zeros + 1 + bits) as usize);
            // Two steps, as there can be no bits.
            let rest = (window << zeros << 1) >> 1 >> (63 - bits);
            (u64::from(zeros) << bits | rest) as u32
        } else {
            let high = unary(r)?;
            let low = if bits > 0 { r.read(bits) } else { 0 };
            (u64::from(high) << bits) as u32 | low
        };
        *out = signed(number);
    }
    Ok(())
}

impl Codings {
    /// Reads how a segment is coded.
    fn read(&mut self, r: &mut BitReader, set: &Set, band: &Band, is_first: bool) -> Result<(), Damage> {
        if !is_first && r.flag() {
            // As the one before, with as many samples that are coded in another
            // way if that was the first one, although nothing starts here.
            return if self.all.is_empty() { Err("a lossless segment is like none") } else { Ok(()) };
        }
        let is_common = r.flag();
        let count = if is_common { 1 } else { set.channels };
        let width = set.parameter_bits;
        self.all.clear();
        for _ in 0..count {
            let is_rice = r.flag();
            let has_apart = !is_common && is_rice && r.flag();
            let apart = if has_apart { r.read(width) + 1 } else { 0 };
            self.all.push(Coding { is_rice, apart, ..Coding::default() });
        }
        let orders = band.reflections.iter().map(Vec::len);
        let largest = orders.clone().max().unwrap_or(0);
        for (coding, order) in self.all.iter_mut().zip(orders) {
            // One bit more for the sign, if there are any.
            let mut read = || {
                let bits = r.read(width);
                if coding.is_rice || bits == 0 { bits } else { bits + 1 }
            };
            if is_first {
                coding.first_bits = read();
                coding.first = if is_common { largest } else { order };
            }
            coding.bits = read();
        }
        if self.all.iter().any(|coding| coding.bits.max(coding.first_bits).max(coding.apart) > 32) {
            return Err("the numbers of a lossless segment are too large");
        }
        Ok(())
    }

    /// Reads the segment that is all of `data`.
    pub(super) fn read_segment(
        &mut self,
        data: &[u8],
        set: &Set,
        index: usize,
        segment: usize,
        checksums: u32,
        out: &mut Out,
    ) -> Result<(), Damage> {
        let band = &set.bands[index];
        let (data, low) = parts(data, band, index, checksums)?;
        let mut r = BitReader::new(data);
        self.read(&mut r, set, band, segment == 0)?;
        let place = segment * set.segment..(segment + 1) * set.segment;
        for channel in 0..set.channels {
            let out = &mut out.high[channel][place.clone()];
            let coding = *self.all.get(channel).unwrap_or(&self.all[0]);
            if coding.first > out.len() {
                return Err("a lossless segment is shorter than its prediction");
            }
            let (first, rest) = out.split_at_mut(coding.first);
            if !coding.is_rice {
                read_linear(&mut r, coding.first_bits, first);
                read_linear(&mut r, coding.bits, rest);
                continue;
            }
            read_rice(&mut r, coding.first_bits, first)?;
            if coding.apart == 0 {
                read_rice(&mut r, coding.bits, rest)?;
                continue;
            }
            // Some large numbers stand apart. Their places come first.
            let place_bits = set.segment.ilog2();
            rest.fill(0);
            for _ in 0..r.read(place_bits) {
                let place = r.read(place_bits) as usize;
                *rest.get_mut(place).ok_or("a number of a lossless segment has no place")? = 1;
            }
            for out in rest {
                if *out == 0 {
                    read_rice(&mut r, coding.bits, std::slice::from_mut(out))?;
                } else {
                    *out = signed(r.read(coding.apart));
                }
            }
        }
        if segment == 0 && index % 2 == 1 {
            let bits = r.read(5) + 1;
            for history in out.history.iter_mut() {
                history.iter_mut().for_each(|out| *out = r.read_signed(bits));
            }
        }
        if r.overrun() {
            return Err("a lossless segment is longer than it says");
        }
        if band.low_size > 0 {
            r = BitReader::new(low);
            for (out, &bits) in out.low.iter_mut().zip(&band.low_bits) {
                let out = &mut out[place.clone()];
                if bits == 0 {
                    out.fill(0);
                } else {
                    out.iter_mut().for_each(|out| *out = r.read(bits) as i32);
                }
            }
        }
        if r.overrun() {
            return Err("a lossless segment is longer than it says");
        }
        Ok(())
    }
}

/// The part of a segment without its low bits, and those, after a look at the
/// checksums as far as the frame has any.
fn parts<'a>(
    data: &'a [u8],
    band: &Band,
    index: usize,
    checksums: u32,
) -> Result<(&'a [u8], &'a [u8]), Damage> {
    // How much has one is a matter of degree: the first band, its low bits, and
    // all other bands.
    let has_first = checksums > if index == 0 { 0 } else { 2 };
    let has_low = checksums > if index == 0 { 1 } else { 2 };
    let low_size = match band.low_size {
        0 => 0,
        size if has_low => size + 2,
        size => size,
    };
    let place = data.len().checked_sub(low_size).ok_or("a lossless segment is longer than it says")?;
    let (first, low) = data.split_at(place);
    if has_first && crc16(first) != 0 || has_low && low_size > 0 && crc16(low) != 0 {
        return Err("a lossless segment is damaged");
    }
    Ok((first, low))
}
