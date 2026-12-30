//! One picture: its packets, their macroblocks, and what is missing.

use std::sync::Arc;

use super::header::{Layer, PictureHeader, PictureKind, Quirks};
use super::macroblock::{Macroblock, Reader, Times};
use super::motion::{predict_half, predict_quarter, Target, Way};
use super::packets::{packets, Packet};
use super::picture::{size_in, Band, Layout, Lines, Mode, Motion, Room, Stored, LARGEST};
use super::tables::{self, dc_scale, REVERSIBLE_INTRA, REVERSIBLE_OTHER};
use super::texture::{
    read_dc_difference, read_other, Around, Damaged, Edge, IntraBlock, LevelCodes, Parsed,
    ShortCodes, Weights,
};
use super::warp::Warp;
use crate::codec::frame_threads::{BandWriter, Stop};
use crate::codec::mpeg2::bits::Bits;
use crate::codec::mpeg2::dct::{self, Coefficients, Place};
use crate::Error;

/// Everything that decoding one picture needs.
pub struct PictureJob {
    pub header: PictureHeader,
    pub layer: Arc<Layer>,
    pub quirks: Quirks,
    pub layout: Layout,
    pub data: Arc<[u8]>,
    /// Where in it the picture is, behind its start code.
    pub range: std::ops::Range<usize>,
    /// The picture before and the one after. An intra picture can have the
    /// first one too, for macroblocks that are missing.
    pub sides: [Option<Stored>; 2],
    pub times: Times,
    pub target: Stored,
    pub writer: BandWriter<Band>,
}

impl PictureJob {
    /// Decodes the picture and publishes its rows. Returns how many macroblocks
    /// were missing, which are then as in the picture before.
    pub fn run(self, stop: &Stop) -> Result<u32, Error> {
        let Self { header, layer, quirks, layout, data, range, sides, times, target, mut writer } =
            self;
        let data = &data[range];
        let count = layout.across * layout.rows;
        let scan = if header.has_alternate_scan {
            &tables::SCANS.vertical
        } else {
            &tables::SCANS.zigzag
        };
        let has_warp = header.kind == PictureKind::Sprite;
        let blank = Kept { number: usize::MAX, scale: 0, below: [Edge::NONE; 4], right: [Edge::NONE; 4] };
        let mut picture = Picture {
            header: &header,
            layer: &layer,
            quirks,
            layout,
            weights: layer.matrices.as_ref().map(|matrices| Weights::new(matrices, scan)),
            scan,
            warp: has_warp.then(|| Warp::new(&layer, &header, quirks)),
            sides: &sides,
            canvas: Canvas {
                band: Band::any(&layout, target.rows_in(0), writer.spare()),
                first_row: 0,
                layout,
                room: [0; LARGEST * LARGEST],
            },
            target: &target,
            writer: &mut writer,
            row: 0,
            is_done: vec![false; count],
            motion: vec![Motion::default(); count],
            kept: std::array::from_fn(|_| vec![blank; layout.across]),
            coefficients: Box::new([[0; 64]; 6]),
            missing: 0,
        };
        let packets = packets(data, &header, &layer, quirks, count);
        let ends = packets[1..].iter().map(|packet| packet.first).chain([count]);
        for (packet, end) in packets.iter().zip(ends) {
            stop.check()?;
            picture.finish_rows(packet.first / layout.across);
            // Whatever is wrong in a packet, the next one starts afresh.
            let _ = picture.packet(packet, end, times, data);
        }
        picture.finish_rows(layout.rows);
        Ok(picture.missing)
    }
}

/// What an intra macroblock leaves behind for others.
#[derive(Clone, Copy)]
struct Kept {
    /// Its number, or `usize::MAX` for one that is not intra.
    number: usize,
    scale: i32,
    /// The first rows of its lower luma blocks and of Cb and Cr.
    below: [Edge; 4],
    /// The first columns of its right luma blocks and of Cb and Cr.
    right: [Edge; 4],
}

/// A picture while it is decoded.
struct Picture<'a> {
    header: &'a PictureHeader,
    layer: &'a Layer,
    quirks: Quirks,
    layout: Layout,
    /// For the first way of quantisation.
    weights: Option<Weights>,
    /// The order of levels in blocks that are not intra.
    scan: &'static [u8; 64],
    warp: Option<Warp>,
    sides: &'a [Option<Stored>; 2],
    target: &'a Stored,
    canvas: Canvas,
    writer: &'a mut BandWriter<Band>,
    /// The first row that can still change.
    row: usize,
    is_done: Vec<bool>,
    motion: Vec<Motion>,
    /// Of the last two rows: the even and the odd one.
    kept: [Vec<Kept>; 2],
    coefficients: Box<[Coefficients; 6]>,
    missing: u32,
}

/// The band that is being filled.
struct Canvas {
    band: Band,
    /// Its first row of macroblocks.
    first_row: usize,
    layout: Layout,
    room: Room,
}

impl Canvas {
    /// Where the first sample of a macroblock is in its plane.
    #[inline(always)]
    fn at(&self, plane: usize, (x, row): (usize, usize)) -> usize {
        let size = size_in(plane);
        (row - self.first_row) * size * self.layout.stride(plane) + x * size
    }

    /// Predicts all three planes of a macroblock.
    #[inline(always)]
    fn compensate(
        &mut self,
        source: &Stored,
        place: (usize, usize),
        motion: &Motion,
        way: Way,
    ) {
        match motion.mode {
            Mode::Skipped | Mode::One => {
                let vector = motion.vectors[0].map(i32::from);
                let all = Lines::all(source);
                self.predict(all, place, Part::ALL, 0, vector, way);
                let vector = way.chroma(vector);
                self.predict(all, place, Part::ALL, 1, vector, way);
                self.predict(all, place, Part::ALL, 2, vector, way);
            }
            Mode::Four => {
                let all = Lines::all(source);
                for (block, vector) in motion.vectors.iter().enumerate() {
                    let vector = vector.map(i32::from);
                    let part = Part { across: 8 * (block % 2), down: 8 * (block / 2), ..Part::EIGHT };
                    self.predict(all, place, part, 0, vector, way);
                }
                let vector = way.chroma_of_four(&motion.vectors);
                self.predict(all, place, Part::ALL, 1, vector, way);
                self.predict(all, place, Part::ALL, 2, vector, way);
            }
            Mode::Fields(parities) => {
                for (field, &is_bottom) in parities.iter().enumerate() {
                    let lines = Lines::field(source, is_bottom);
                    let part = Part { field: Some(field), ..Part::ALL };
                    let vector = motion.fields[field].map(i32::from);
                    if way.is_quarter {
                        // The filter sees no more than eight samples of a line.
                        for across in [0, 8] {
                            let part = Part { across, field: Some(field), ..Part::EIGHT };
                            self.predict(lines, place, part, 0, vector, way);
                        }
                    } else {
                        self.predict(lines, place, part, 0, vector, way);
                    }
                    let vector = way.chroma_of_field(vector);
                    self.predict(lines, place, part, 1, vector, way);
                    self.predict(lines, place, part, 2, vector, way);
                }
            }
        }
    }

    /// Predicts a part of a macroblock in one plane.
    #[inline(always)]
    fn predict(
        &mut self,
        lines: Lines,
        place: (usize, usize),
        part: Part,
        plane: usize,
        vector: [i32; 2],
        way: Way,
    ) {
        let stride = self.layout.stride(plane);
        let size = if plane == 0 { part.size } else { 8 };
        let at = self.at(plane, place);
        let from = (place.0 * size_in(plane) + part.across, place.1 * size_in(plane) + part.down);
        let at = at + part.down * stride + part.across;
        let (at, step, height, from) = match part.field {
            None => (at, 1, size, from),
            Some(field) => (at + field * stride, 2, size_in(plane) / 2, (from.0, from.1 / 2)),
        };
        let target = Target {
            samples: &mut self.band.planes[plane][at..],
            stride: step * stride,
            size: (size, height),
        };
        if plane == 0 && way.is_quarter {
            predict_quarter(target, lines, from, vector, way, &mut self.room);
        } else {
            predict_half(target, lines, plane, from, vector, way, &mut self.room);
        }
    }
}

/// The part of a macroblock that a prediction is for, in luma.
#[derive(Clone, Copy)]
struct Part {
    size: usize,
    across: usize,
    down: usize,
    /// Only the lines of one field.
    field: Option<usize>,
}

impl Part {
    const ALL: Self = Self { size: 16, across: 0, down: 0, field: None };
    const EIGHT: Self = Self { size: 8, ..Self::ALL };
}

impl Picture<'_> {
    /// Fills in what is missing in the rows before `row`, and publishes them.
    fn finish_rows(&mut self, row: usize) {
        let across = self.layout.across;
        while self.row < row {
            let numbers = self.row * across..(self.row + 1) * across;
            if self.is_done[numbers.clone()].contains(&false) {
                self.conceal();
            }
            let at = (self.row - self.canvas.first_row) * across;
            self.canvas.band.motion[at..at + across].copy_from_slice(&self.motion[numbers]);
            self.row += 1;
            let is_last = self.row == self.layout.rows;
            if is_last || self.row == self.canvas.first_row + self.target.rows_per_band() {
                let next = if is_last {
                    Band::any(&self.layout, 0, None)
                } else {
                    let index = self.row / self.target.rows_per_band();
                    Band::any(&self.layout, self.target.rows_in(index), self.writer.spare())
                };
                self.writer.publish(std::mem::replace(&mut self.canvas.band, next));
                self.canvas.first_row = self.row;
            }
        }
    }

    /// Fills in the macroblocks that this row has not got.
    #[cold]
    fn conceal(&mut self) {
        for x in 0..self.layout.across {
            let number = self.row * self.layout.across + x;
            if self.is_done[number] {
                continue;
            }
            self.missing += 1;
            self.motion[number] = Motion::default();
            if let Some(source) = &self.sides[0] {
                let way = Way::default();
                self.canvas.compensate(source, (x, self.row), &Motion::default(), way);
                continue;
            }
            for plane in 0..3 {
                let at = self.canvas.at(plane, (x, self.row));
                let stride = self.layout.stride(plane);
                let lines = self.canvas.band.planes[plane][at..].chunks_mut(stride);
                for line in lines.take(size_in(plane)) {
                    line[..size_in(plane)].fill(128);
                }
            }
        }
    }

    /// Decodes the macroblocks of a packet, up to the one with number `end`.
    fn packet(&mut self, packet: &Packet, end: usize, times: Times, data: &[u8]) -> Parsed<()> {
        // Only what comes before the next packet.
        let data = &data[packet.start / 8..packet.end.div_ceil(8)];
        let bits = &mut Bits::new(data);
        if !packet.start.is_multiple_of(8) {
            bits.read(packet.start as u32 % 8);
        }
        let mut reader = Reader {
            header: self.header,
            layer: self.layer,
            times,
            warp: self.warp,
            scale: packet.scale,
            first: packet.first,
            predictors: Default::default(),
        };
        let numbers = packet.first..end;
        if self.header.kind == PictureKind::Bidirectional {
            return self.bidirectional(&mut reader, bits, numbers);
        }
        if self.layer.is_partitioned {
            return self.partitions(&mut reader, bits, numbers);
        }
        let across = self.layout.across;
        for number in numbers {
            let place = self.place(number);
            let new = reader.read(bits, &mut self.motion, place, across)?;
            match (self.layer.is_short, new.is_intra) {
                (true, _) => self.rebuild(bits, &ShortCodes, &new, place, packet.first)?,
                (_, true) => self.rebuild(bits, &tables::INTRA, &new, place, packet.first)?,
                _ => self.rebuild(bits, &tables::OTHER, &new, place, packet.first)?,
            }
            if bits.is_overrun() {
                return Err(Damaged);
            }
            self.is_done[number] = true;
        }
        Ok(())
    }

    /// Where the macroblock with this number is. No row before it changes any
    /// more.
    #[inline(always)]
    fn place(&mut self, number: usize) -> (usize, usize) {
        let place = (number % self.layout.across, number / self.layout.across);
        if place.1 > self.row {
            self.finish_rows(place.1);
        }
        place
    }

    fn bidirectional(
        &mut self,
        reader: &mut Reader,
        bits: &mut Bits,
        numbers: std::ops::Range<usize>,
    ) -> Parsed<()> {
        let sides = self.sides;
        let other = sides[1].as_ref().ok_or(Damaged)?;
        let first = reader.first;
        for number in numbers {
            let place = self.place(number);
            if place.0 == 0 {
                reader.predictors = Default::default();
            }
            let new = reader.read_bidirectional(bits, &other.motion(place.1)[place.0])?;
            self.rebuild(bits, &tables::OTHER, &new, place, first)?;
            if bits.is_overrun() {
                return Err(Damaged);
            }
            self.is_done[number] = true;
        }
        Ok(())
    }

    /// Decodes a packet in which vectors and levels are apart, 6.2.5.3.
    fn partitions(
        &mut self,
        reader: &mut Reader,
        bits: &mut Bits,
        numbers: std::ops::Range<usize>,
    ) -> Parsed<()> {
        // What comes between the two parts, and how many bits it has.
        let (marker, size) = if self.header.kind == PictureKind::Intra {
            (0b110_1011_0000_0000_0001, 19)
        } else {
            (0b1_1111_0000_0000_0001, 17)
        };
        let across = self.layout.across;
        let mut parsed = Vec::new();
        for number in numbers.clone() {
            if number > numbers.start && bits.peek(size) == marker {
                break;
            }
            let place = (number % across, number / across);
            parsed.push(reader.read_first(bits, &mut self.motion, place, across)?);
            if bits.is_overrun() {
                return Err(Damaged);
            }
        }
        if bits.read(size) != marker {
            return Err(Damaged);
        }
        // From here on the vectors are known to be right.
        for (new, kind_code) in &mut parsed {
            reader.read_second(bits, new, *kind_code)?;
        }
        if bits.is_overrun() {
            return Err(Damaged);
        }
        for (number, (new, _)) in numbers.zip(&parsed) {
            let place = self.place(number);
            match (self.layer.has_reversible_codes, new.is_intra) {
                (true, true) => self.rebuild(bits, &*REVERSIBLE_INTRA, new, place, reader.first)?,
                (true, false) => self.rebuild(bits, &*REVERSIBLE_OTHER, new, place, reader.first)?,
                (_, true) => self.rebuild(bits, &tables::INTRA, new, place, reader.first)?,
                _ => self.rebuild(bits, &tables::OTHER, new, place, reader.first)?,
            }
            if bits.is_overrun() {
                return Err(Damaged);
            }
            self.is_done[number] = true;
        }
        Ok(())
    }

    /// Predicts a macroblock and adds its blocks, which are read from `bits`.
    #[inline(always)]
    fn rebuild(
        &mut self,
        bits: &mut Bits,
        codes: &impl LevelCodes,
        new: &Macroblock,
        place: (usize, usize),
        first: usize,
    ) -> Parsed<()> {
        if new.is_intra {
            return self.intra(bits, codes, new, place, first);
        }
        self.kept[place.1 % 2][place.0].number = usize::MAX;
        self.compensate(new, place);
        if new.pattern == 0 {
            return Ok(());
        }
        let mut places = Places::default();
        for block in 0..6 {
            if new.pattern >> (5 - block) & 1 == 0 {
                continue;
            }
            let out = &mut self.coefficients[block];
            let is_flat = read_other(bits, codes, self.scan, self.weights.as_ref(), new.scale, out);
            match is_flat {
                Ok(is_flat) => self.place_block(new, place, block, is_flat, &mut places),
                Err(Damaged) => {
                    self.coefficients.fill([0; 64]);
                    return Err(Damaged);
                }
            }
        }
        self.put::<false>(&places);
        Ok(())
    }

    fn compensate(&mut self, new: &Macroblock, place: (usize, usize)) {
        if let (Some(warp), Some(source), true) = (&self.warp, &self.sides[0], new.is_global) {
            for plane in 0..3 {
                let at = self.canvas.at(plane, place);
                let size = size_in(plane);
                let target = Target {
                    samples: &mut self.canvas.band.planes[plane][at..],
                    stride: self.layout.stride(plane),
                    size: (size, size),
                };
                let from = (place.0 * size, place.1 * size);
                warp.predict(target, Lines::all(source), plane, from);
            }
            return;
        }
        let mut way = Way {
            is_quarter: self.layer.has_quarter_samples,
            chroma: self.quirks.chroma,
            rounds_down: self.header.rounds_down,
            is_second: false,
        };
        for (source, motion) in self.sides.iter().zip(&new.motion) {
            if let (Some(source), Some(motion)) = (source, motion) {
                self.canvas.compensate(source, place, motion, way);
                way.is_second = true;
            }
        }
    }

    /// Reads and sets the blocks of an intra macroblock, 7.3.
    #[inline(always)]
    fn intra(
        &mut self,
        bits: &mut Bits,
        codes: &impl LevelCodes,
        new: &Macroblock,
        (x, row): (usize, usize),
        first: usize,
    ) -> Parsed<()> {
        const NONE: (Edge, i32) = (Edge::NONE, 1);
        let across = self.layout.across;
        let number = row * across + x;
        let is_short = self.layer.is_short;
        let dc_scales = if is_short { [8; 2] } else { dc_scale(new.scale) };
        // Those that are intra and in the same packet.
        let near = |is_inside: bool, back: usize| {
            let is_inside = is_inside && number >= first + back && !is_short;
            let near = &self.kept[(number.wrapping_sub(back) / across) % 2];
            is_inside
                .then(|| &near[(number - back) % across])
                .filter(|near| near.number == number - back)
        };
        let left = near(x > 0, 1);
        let above = near(true, across);
        let corner = near(x > 0, across + 1);
        let left_edge = |i: usize| left.map_or(NONE, |near| (near.right[i], near.scale));
        let above_edge = |i: usize| above.map_or(NONE, |near| (near.below[i], near.scale));
        let corner_dc = |i: usize| corner.map_or(Edge::NONE.dc, |near| near.below[i].dc);

        let mut places = Places::default();
        // The first column and the first row of each block.
        let mut own = [[Edge::NONE; 2]; 6];
        for block in 0..6 {
            let own_edge = |block: usize, side: usize| (own[block][side], new.scale);
            let around = match block {
                0 => Around { left: left_edge(0), above: above_edge(0), corner: corner_dc(1) },
                1 => Around {
                    left: own_edge(0, 0),
                    above: above_edge(1),
                    corner: above_edge(0).0.dc,
                },
                2 => Around {
                    left: left_edge(1),
                    above: own_edge(0, 1),
                    corner: left_edge(0).0.dc,
                },
                3 => Around {
                    left: own_edge(2, 0),
                    above: own_edge(1, 1),
                    corner: own[0][0].dc,
                },
                _ => Around {
                    left: left_edge(block - 2),
                    above: above_edge(block - 2),
                    corner: corner_dc(block - 2),
                },
            };
            let is_chroma = block > 3;
            let result = (|| {
                let dc = if is_short {
                    // 255 stands for 128, which would look like a start code.
                    match bits.read(8) as i32 {
                        0 | 128 => return Err(Damaged),
                        255 => Some(0),
                        dc => Some(dc - 128),
                    }
                } else if !new.has_dc_codes {
                    None
                } else if self.layer.is_partitioned {
                    Some(i32::from(new.dc[block]))
                } else {
                    Some(read_dc_difference(bits, is_chroma)?)
                };
                let block_rules = IntraBlock {
                    weights: self.weights.as_ref(),
                    scale: new.scale,
                    dc_scale: dc_scales[usize::from(is_chroma)],
                    dc,
                    is_coded: new.pattern >> (5 - block) & 1 != 0,
                    has_prediction: new.has_prediction,
                    has_alternate_scan: self.header.has_alternate_scan,
                };
                block_rules.read(bits, codes, &around, &mut self.coefficients[block])
            })();
            match result {
                Ok((is_flat, edges)) => {
                    if !is_short {
                        own[block] = edges;
                    }
                    self.place_block(new, (x, row), block, is_flat, &mut places);
                }
                Err(Damaged) => {
                    self.coefficients.fill([0; 64]);
                    return Err(Damaged);
                }
            }
        }
        self.put::<true>(&places);
        self.kept[row % 2][x] = Kept {
            number,
            scale: new.scale,
            below: [own[2][1], own[3][1], own[4][1], own[5][1]],
            right: [own[1][0], own[3][0], own[4][0], own[5][0]],
        };
        Ok(())
    }

    /// Notes where a block goes.
    #[inline(always)]
    fn place_block(
        &self,
        new: &Macroblock,
        place: (usize, usize),
        block: usize,
        is_flat: bool,
        places: &mut Places,
    ) {
        let plane = block.saturating_sub(3);
        let stride = self.layout.stride(plane);
        let at = self.canvas.at(plane, place);
        let (at, step) = match (plane, new.has_field_blocks) {
            (0, true) => (at + block / 2 * stride + block % 2 * 8, 2 * stride),
            (0, false) => (at + block / 2 * 8 * stride + block % 2 * 8, stride),
            _ => (at, stride),
        };
        let place = Place { block, plane, at, step };
        if is_flat {
            places.flat[places.flat_count] = place;
            places.flat_count += 1;
        } else {
            places.other[places.count] = place;
            places.count += 1;
        }
    }

    /// Transforms the blocks that were read.
    #[inline(always)]
    fn put<const IS_INTRA: bool>(&mut self, places: &Places) {
        for place in &places.flat[..places.flat_count] {
            let block = &mut self.coefficients[place.block];
            let dc = i32::from(std::mem::take(&mut block[0]));
            block[63] = 0;
            let samples = &mut self.canvas.band.planes[place.plane][place.at..];
            dct::put_flat(samples, place.step, (dc + 4) >> 3, IS_INTRA);
        }
        if places.count > 0 {
            let [y, cb, cr] = &mut self.canvas.band.planes;
            let planes = &mut [&mut y[..], &mut cb[..], &mut cr[..]];
            let places = &places.other[..places.count];
            dct::put_blocks::<IS_INTRA>(&mut self.coefficients[..], places, planes);
        }
    }
}

/// Where the blocks of a macroblock go: those with one value for all samples,
/// and the others.
#[derive(Default)]
struct Places {
    flat: [Place; 6],
    flat_count: usize,
    other: [Place; 6],
    count: usize,
}
