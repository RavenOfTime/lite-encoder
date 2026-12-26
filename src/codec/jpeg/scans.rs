//! Decoding the scans of a frame: sequential ones (clause F.2) straight into
//! samples, and progressive ones (clause G.2) into coefficients first.

use std::ops::Range;

use super::dct::{
    inverse, inverse_factors, inverse_flat, inverse_small, Block, LEVEL_SHIFT, PLACES,
};
use super::huffman::{Bits, DecodeTable, Step};
use super::markers::{marker, FrameComponent, FrameHeader, Parsed, ScanHeader, Tables};

/// Scans that a progressive picture may have. Files have about ten.
const MOST_SCANS: usize = 256;

/// A coefficient that no scan has brought yet.
const UNKNOWN: u32 = u32::MAX;

/// The samples of one component, as far as they have been decoded.
#[derive(Debug, Clone)]
pub(super) struct Plane {
    pub header: FrameComponent,
    /// Samples in a row and rows (clause A.1.1).
    pub width: usize,
    pub height: usize,
    /// Blocks in a row, with those that only fill up the last units of an
    /// interleaved scan.
    across: usize,
    /// All blocks, each row of samples `8 * across` long.
    pub samples: Vec<u8>,
    /// For a progressive picture 64 for each block.
    coefficients: Vec<i16>,
    /// The bit position that each coefficient is known to, in zig-zag order.
    known: [u32; 64],
    /// The quantisers at the time of its first scan, if there were any yet.
    factors: Option<[f32; 64]>,
}

impl Plane {
    pub fn stride(&self) -> usize {
        8 * self.across
    }

    fn block(&mut self, x: usize, y: usize) -> &mut [i16; 64] {
        let at = y * self.across + x;
        &mut self.coefficients.as_chunks_mut::<64>().0[at]
    }

    #[inline(always)]
    fn store(&mut self, x: usize, y: usize, block: &[[u8; 8]; 8]) {
        let stride = self.stride();
        let start = 8 * y * stride + 8 * x;
        let place = &mut self.samples[start..start + 7 * stride + 8];
        for (i, row) in block.iter().enumerate() {
            place[i * stride..i * stride + 8].copy_from_slice(row);
        }
    }

    /// Turn the coefficients of a progressive picture into samples.
    fn finish(&mut self) {
        let coefficients = std::mem::take(&mut self.coefficients);
        let Some(factors) = self.factors else { return };
        let mut by_place = [0.0; 64];
        for (&place, factor) in PLACES.iter().zip(factors) {
            by_place[usize::from(place)] = factor;
        }
        let across = self.across;
        for y in 0..self.height.div_ceil(8) {
            for x in 0..self.width.div_ceil(8) {
                let block = &coefficients.as_chunks::<64>().0[y * across + x];
                let mut scaled = [[0.0; 8]; 8];
                for (i, scaled) in scaled.as_flattened_mut().iter_mut().enumerate() {
                    *scaled = f32::from(block[i]) * by_place[i];
                }
                scaled[0][0] += LEVEL_SHIFT;
                let is_flat = block[1..].iter().fold(0, |all, &value| all | value) == 0;
                let samples = if is_flat { inverse_flat(scaled[0][0]) } else { inverse(&scaled) };
                self.store(x, y, &samples);
            }
        }
    }
}

/// A block of a unit: whose it is, and its place in the unit.
#[derive(Debug, Clone, Copy)]
struct Part {
    component: usize,
    x: usize,
    y: usize,
}

/// The order of the blocks in a scan (clause A.2).
#[derive(Debug, Clone)]
struct Units {
    across: usize,
    count: usize,
    parts: Vec<Part>,
    /// How many blocks each component moves on from unit to unit.
    steps: [(usize, usize); 4],
}

/// A frame whose scans are being decoded.
#[derive(Debug, Clone)]
pub(super) struct Frame {
    pub header: FrameHeader,
    pub planes: Vec<Plane>,
    /// Units in a row and rows of them when all components are interleaved.
    units: (usize, usize),
    scans: usize,
}

impl Frame {
    /// Get ready for the scans in `data_size` bytes. Refuse a picture that
    /// these could never fill: a hostile file of a few bytes must not take
    /// memory for the largest picture there is.
    pub fn new(header: FrameHeader, data_size: usize) -> Parsed<Frame> {
        let most = |factor: fn(&FrameComponent) -> usize| header.components.iter().map(factor).max();
        let across = most(|component| component.across).unwrap_or(1);
        let down = most(|component| component.down).unwrap_or(1);
        let units = (header.width.div_ceil(8 * across), header.height.div_ceil(8 * down));
        let blocks: usize = header.components.iter().map(|c| c.across * c.down).sum();
        // Every block takes a bit at least. Files that have lost up to 15 of
        // 16 parts are still worth decoding.
        if units.0 * units.1 * blocks / 16 > data_size * 8 {
            return Err(format!(
                "{data_size} bytes are not enough for a {}x{} picture",
                header.width, header.height
            ));
        }
        let planes = header.components.iter().map(|&component| {
            let (across_blocks, down_blocks) = (units.0 * component.across, units.1 * component.down);
            let samples = across_blocks * down_blocks * 64;
            Plane {
                header: component,
                width: (header.width * component.across).div_ceil(across),
                height: (header.height * component.down).div_ceil(down),
                across: across_blocks,
                samples: vec![128; samples],
                coefficients: vec![0; if header.is_progressive { samples } else { 0 }],
                known: [UNKNOWN; 64],
                factors: None,
            }
        });
        Ok(Frame { planes: planes.collect(), units, scans: 0, header })
    }

    /// Whether a scan has been decoded, or a part of one.
    pub fn is_started(&self) -> bool {
        self.planes.iter().any(|plane| plane.known[0] != UNKNOWN)
    }

    /// Whether some scan of every component has been decoded.
    pub fn is_complete(&self) -> bool {
        self.planes.iter().all(|plane| plane.known[0] != UNKNOWN)
    }

    pub fn finish(&mut self) {
        if self.header.is_progressive {
            self.planes.iter_mut().for_each(Plane::finish);
        }
    }

    fn units(&self, scan: &ScanHeader) -> Units {
        let mut steps = [(1, 1); 4];
        if let [alone] = scan.components[..] {
            // Clause A.2.2: only the blocks that hold samples.
            let plane = &self.planes[alone.index];
            let across = plane.width.div_ceil(8);
            let count = across * plane.height.div_ceil(8);
            return Units { across, count, parts: vec![Part { component: 0, x: 0, y: 0 }], steps };
        }
        let mut parts = Vec::new();
        for (component, entry) in scan.components.iter().enumerate() {
            let header = self.planes[entry.index].header;
            steps[component] = (header.across, header.down);
            for y in 0..header.down {
                parts.extend((0..header.across).map(|x| Part { component, x, y }));
            }
        }
        Units { across: self.units.0, count: self.units.0 * self.units.1, parts, steps }
    }

    /// Decode a scan from its entropy-coded data. An error says what is wrong
    /// with it; what came before that stays in the picture.
    pub fn read_scan(&mut self, scan: &ScanHeader, tables: &Tables, data: &ScanData) -> Parsed<()> {
        self.scans += 1;
        if self.scans > MOST_SCANS {
            return Err(format!("more than {MOST_SCANS} scans"));
        }
        let mut coders = Vec::with_capacity(scan.components.len());
        for component in &scan.components {
            let plane = &mut self.planes[component.index];
            let known = &mut plane.known[scan.first..=scan.last];
            let before = if scan.high == 0 { UNKNOWN } else { scan.high };
            if known.iter().any(|&bit| bit != before) {
                return Err("the scans are out of order".into());
            }
            if plane.factors.is_none() {
                let quantisers = tables.quantisers[plane.header.quantisers].as_ref();
                let quantisers = quantisers.ok_or("a quantisation table is missing")?;
                plane.factors = Some(inverse_factors(quantisers));
            }
            // A bit more of the first coefficient needs no table, and the
            // first coefficients of a progressive picture none for the others.
            let dc = tables.dc[component.dc].as_ref();
            let ac = tables.ac[component.ac].as_ref();
            if (scan.first == 0 && scan.high == 0 && dc.is_none()) || (scan.last > 0 && ac.is_none())
            {
                return Err("a Huffman table is missing".into());
            }
            known.fill(scan.low);
            coders.push(Coder { plane: component.index, dc, ac });
        }

        let units = self.units(scan);
        let interval = match tables.restart_interval {
            0 => units.count,
            interval => interval,
        };
        let mut done = 0;
        let mut is_sound = true;
        for (first, range) in data.intervals(interval) {
            let last = (first + interval).min(units.count);
            if first >= last {
                break;
            }
            let bits = Bits::new(&data.bytes[range]);
            let read = if self.header.is_progressive {
                self.progressive_interval(scan, &units, &coders, bits, first..last)
            } else {
                self.sequential_interval(&units, &coders, bits, first..last)
            };
            is_sound &= read.is_some();
            done += last - first;
        }
        if !is_sound || done < units.count {
            return Err("the picture data is damaged or incomplete".into());
        }
        Ok(())
    }

    /// Decode the units between two restarts. `None` says that the data broke
    /// off or was wrong.
    fn sequential_interval(
        &mut self,
        units: &Units,
        coders: &[Coder],
        mut bits: Bits,
        range: Range<usize>,
    ) -> Option<()> {
        // Clause F.2.1.3.1: the predictions start at 0 again.
        let mut predictions = [0i32; 4];
        for unit in range {
            let (unit_x, unit_y) = (unit % units.across, unit / units.across);
            for part in &units.parts {
                let coder = &coders[part.component];
                let plane = &mut self.planes[coder.plane];
                let mut block = [[0.0; 8]; 8];
                let prediction = &mut predictions[part.component];
                let factors = plane.factors.as_ref()?;
                let end =
                    read_block(&mut bits, coder.dc?, coder.ac?, prediction, factors, &mut block)?;
                if bits.is_overrun() {
                    return None;
                }
                let samples = match end {
                    1 => inverse_flat(block[0][0]),
                    // The first four diagonals.
                    2..=10 => inverse_small(&block),
                    _ => inverse(&block),
                };
                let step = units.steps[part.component];
                plane.store(unit_x * step.0 + part.x, unit_y * step.1 + part.y, &samples);
            }
        }
        Some(())
    }

    /// The same for a progressive scan.
    fn progressive_interval(
        &mut self,
        scan: &ScanHeader,
        units: &Units,
        coders: &[Coder],
        mut bits: Bits,
        range: Range<usize>,
    ) -> Option<()> {
        let mut predictions = [0i32; 4];
        // Blocks still to come whose band has ended already (clause G.1.2.2).
        let mut ended = 0;
        let mut unit = range.start;
        while unit < range.end {
            let (unit_x, unit_y) = (unit % units.across, unit / units.across);
            for part in &units.parts {
                let coder = &coders[part.component];
                let step = units.steps[part.component];
                let (x, y) = (unit_x * step.0 + part.x, unit_y * step.1 + part.y);
                let block = self.planes[coder.plane].block(x, y);
                match (scan.first, scan.high) {
                    (0, 0) => {
                        let difference = read_difference(&mut bits, coder.dc?)?;
                        let prediction = &mut predictions[part.component];
                        *prediction = prediction.wrapping_add(difference);
                        block[0] = (*prediction << scan.low) as i16;
                    }
                    (0, _) => block[0] |= (bits.read(1) << scan.low) as i16,
                    (_, 0) => ended = read_band(&mut bits, coder.ac?, scan, block)?,
                    _ => refine_band(&mut bits, coder.ac?, scan, block, &mut ended)?,
                }
            }
            if bits.is_overrun() {
                return None;
            }
            unit += 1;
            if scan.high == 0 {
                unit += ended as usize;
                ended = 0;
            }
        }
        Some(())
    }
}

/// A component of a scan with its Huffman tables.
#[derive(Debug, Clone, Copy)]
struct Coder<'a> {
    plane: usize,
    dc: Option<&'a DecodeTable>,
    ac: Option<&'a DecodeTable>,
}

/// Clause F.2.2.1.
#[inline(always)]
fn read_difference(bits: &mut Bits, table: &DecodeTable) -> Option<i32> {
    Some(match bits.coefficient(table)? {
        Step::Value(_, difference) => difference,
        Step::Special(_) => 0,
    })
}

/// Read a block of a sequential scan into an empty one, multiplied by the
/// factors. Returns how many coefficients there are up to the last that is not
/// 0, in zig-zag order.
#[inline(always)]
fn read_block(
    bits: &mut Bits,
    dc: &DecodeTable,
    ac: &DecodeTable,
    prediction: &mut i32,
    factors: &[f32; 64],
    block: &mut Block,
) -> Option<usize> {
    let block = block.as_flattened_mut();
    *prediction = prediction.wrapping_add(read_difference(bits, dc)?);
    block[0] = *prediction as f32 * factors[0] + LEVEL_SHIFT;
    let mut next = 1;
    while next < 64 {
        match bits.coefficient(ac)? {
            Step::Value(zeros, value) => {
                next += zeros;
                let place = usize::from(*PLACES.get(next)?);
                block[place] = value as f32 * factors[next];
                next += 1;
            }
            // Clause F.2.2.2: 16 zeros, or the end of the block.
            Step::Special(15) => next += 16,
            Step::Special(_) => break,
        }
    }
    Some(next)
}

/// The first scan of a band of coefficients (clause G.1.2.2). Returns how many
/// blocks after this one have nothing in the band.
fn read_band(
    bits: &mut Bits,
    table: &DecodeTable,
    scan: &ScanHeader,
    block: &mut [i16; 64],
) -> Option<u32> {
    let mut next = scan.first;
    while next <= scan.last {
        match bits.coefficient(table)? {
            Step::Value(zeros, value) => {
                next += zeros;
                if next > scan.last {
                    return None;
                }
                block[usize::from(PLACES[next])] = (value << scan.low) as i16;
                next += 1;
            }
            Step::Special(15) => next += 16,
            // Table G.1: 2^run blocks, and as many bits to add to that.
            Step::Special(size) => return Some((1 << size) + bits.read(size) - 1),
        }
    }
    Some(0)
}

/// One more bit for a band of coefficients (clause G.1.2.3).
fn refine_band(
    bits: &mut Bits,
    table: &DecodeTable,
    scan: &ScanHeader,
    block: &mut [i16; 64],
    ended: &mut u32,
) -> Option<()> {
    let bit = 1i16 << scan.low;
    let mut next = scan.first;
    while *ended == 0 && next <= scan.last {
        // Some zeros to pass over, and then a new coefficient or one more.
        let (mut zeros, new) = match bits.coefficient(table)? {
            Step::Value(zeros, value @ (1 | -1)) => (zeros, value as i16 * bit),
            Step::Value(..) => return None,
            Step::Special(15) => (15, 0),
            Step::Special(size) => {
                *ended = (1 << size) + bits.read(size);
                break;
            }
        };
        while next <= scan.last {
            let value = &mut block[usize::from(PLACES[next])];
            next += 1;
            if *value != 0 {
                refine(bits, value, bit);
            } else if zeros == 0 {
                *value = new;
                break;
            } else {
                zeros -= 1;
            }
        }
    }
    if *ended > 0 {
        *ended -= 1;
        for &place in &PLACES[next..=scan.last.max(next - 1)] {
            let value = &mut block[usize::from(place)];
            if *value != 0 {
                refine(bits, value, bit);
            }
        }
    }
    Some(())
}

/// Read whether a coefficient that is not 0 moves away from it by `bit`.
#[inline(always)]
fn refine(bits: &mut Bits, value: &mut i16, bit: i16) {
    if bits.read(1) == 1 {
        *value = value.wrapping_add(value.signum() * bit);
    }
}

/// The entropy-coded data of a scan, without stuffed bytes and markers.
#[derive(Debug, Clone, Default)]
pub(super) struct ScanData {
    bytes: Vec<u8>,
    /// Where the data after each restart marker starts, and the marker's
    /// number.
    restarts: Vec<(usize, usize)>,
}

impl ScanData {
    /// Take the data at the start of `from`, up to the next marker segment.
    /// Returns how long it is there.
    pub fn read(&mut self, from: &[u8], has_restarts: bool) -> usize {
        self.bytes.clear();
        self.restarts.clear();
        let mut at = 0;
        loop {
            let length = until_marker(&from[at..]);
            self.bytes.extend_from_slice(&from[at..at + length]);
            at += length;
            // Clause F.1.2.3: a zero byte is stuffed after 0xFF. There may be
            // more than one 0xFF before a marker.
            let fill = from[at..].iter().take_while(|&&byte| byte == 0xFF).count();
            let Some(&code) = from.get(at + fill) else {
                return from.len();
            };
            match code {
                marker::RST0..=marker::RST7 if has_restarts => {
                    let number = usize::from(code - marker::RST0);
                    self.restarts.push((self.bytes.len(), number));
                }
                marker::SOF0..=0xCF | marker::SOI..=0xEF | 0xFE => return at,
                // What no scan can have was a stuffed byte once.
                _ => self.bytes.push(0xFF),
            }
            at += fill + 1;
        }
    }

    /// The first unit of each interval, and its bytes. Where a marker has not
    /// the number that comes next, intervals were lost or came twice.
    fn intervals(&self, length: usize) -> impl Iterator<Item = (usize, Range<usize>)> + '_ {
        let ends = self.restarts.iter().map(|&(start, _)| start).chain([self.bytes.len()]);
        let numbers = self.restarts.iter().map(|&(_, number)| Some(number));
        let starts = [0].into_iter().chain(self.restarts.iter().map(|&(start, _)| start));
        let mut interval = 0;
        [None].into_iter().chain(numbers).zip(starts.zip(ends)).filter_map(
            move |(number, (start, end))| {
                if let Some(number) = number {
                    // The marker after interval 0 has number 0.
                    let ahead = (number + 8 - interval % 8) % 8;
                    if ahead > 3 {
                        return None;
                    }
                    interval += 1 + ahead;
                }
                Some((interval * length, start..end))
            },
        )
    }
}

/// How many bytes there are before the next 0xFF.
fn until_marker(data: &[u8]) -> usize {
    let (chunks, _) = data.as_chunks::<32>();
    let has_marker =
        |chunk: &&[u8; 32]| chunk.iter().fold(false, |found, &byte| found | (byte == 0xFF));
    let clean = 32 * chunks.iter().take_while(|chunk| !has_marker(chunk)).count();
    clean + data[clean..].iter().take_while(|&&byte| byte != 0xFF).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stuffed_bytes_and_restarts_are_taken_out() {
        let mut data = ScanData::default();
        let mut bytes = vec![7; 40];
        bytes.extend([0xFF, 0, 1, 0xFF, 0xFF, 0xD0, 2, 0xFF, 0xD1, 3, 0xFF, 0x33, 4]);
        let end = bytes.len();
        bytes.extend([0xFF, 0xD9, 5]);
        assert_eq!(data.read(&bytes, true), end);
        let mut expected = vec![7; 40];
        expected.extend([0xFF, 1, 2, 3, 0xFF, 4]);
        assert_eq!(data.bytes, expected);
        assert_eq!(data.restarts, [(42, 0), (43, 1)]);
        assert_eq!(data.read(&bytes[..end + 1], false), end + 1);
        assert_eq!(data.bytes, [&[7; 40][..], &[0xFF, 1, 0xFF, 2, 0xFF, 3, 0xFF, 4]].concat());
    }

    #[test]
    fn lost_and_double_intervals_are_noticed() {
        let starts = |numbers: &[usize]| -> Vec<usize> {
            let restarts = numbers.iter().map(|&number| (0, number)).collect();
            ScanData { bytes: Vec::new(), restarts }.intervals(10).map(|(first, _)| first).collect()
        };
        let whole: Vec<usize> = (0..20).map(|i| i % 8).collect();
        assert_eq!(starts(&whole), (0..21).map(|i| i * 10).collect::<Vec<_>>());
        assert_eq!(starts(&[0, 3, 4]), [0, 10, 40, 50]);
        assert_eq!(starts(&[0, 1, 0, 1, 2]), [0, 10, 20, 30]);
    }
}
