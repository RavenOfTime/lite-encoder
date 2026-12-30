//! One picture: its packets, their macroblocks, and what is missing.

use std::sync::Arc;

use super::header::{Layer, PictureHeader, PictureKind, Quirks};
use super::intra::{Around, Rules};
use super::macroblock::{Macroblock, Reader, Times};
use super::motion::{predict_quarter, HalfBlock, Target, Way};
use super::packets::{packets, Packet};
use super::picture::{size_in, Band, Layout, Lines, Mode, Motion, Room, Stored, LARGEST};
use super::tables::{self, REVERSIBLE_INTRA, REVERSIBLE_OTHER};
use super::texture::{
    read_dc_difference, read_levels, read_other, Damaged, LevelCodes, Parsed, ShortCodes, Weights,
};
use super::warp::Warp;
use crate::codec::frame_threads::{BandWriter, Stop};
use crate::codec::mpeg2::bits::Bits;
use crate::codec::mpeg2::dct::{self, Coefficients, Place};
use crate::Error;

mod conceal;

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
        let weights = layer.matrices.as_ref().map(|matrices| Weights::new(matrices, scan));
        let mut picture = Picture {
            header: &header,
            layer: &layer,
            quirks,
            layout,
            weights: weights.as_ref(),
            scan,
            warp: has_warp.then(|| Warp::new(&layer, &header, quirks)),
            sides: &sides,
            times,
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
            around: Around::new(layout.across),
            coefficients: Box::new([[0; 64]; 6]),
            waiting: [Place::default(); 6],
            missing: 0,
            has_packets: false,
        };
        let packets = packets(data, &header, &layer, quirks, count);
        picture.has_packets = packets.len() > 1;
        let ends = packets[1..].iter().map(|packet| packet.first).chain([count]);
        for (packet, end) in packets.iter().zip(ends) {
            stop.check()?;
            picture.finish_rows(packet.first / layout.across);
            // Whatever is wrong in a packet, the next one starts afresh.
            let _ = picture.packet(packet, end, data);
        }
        picture.finish_rows(layout.rows);
        Ok(picture.missing)
    }
}

/// A picture while it is decoded.
struct Picture<'a> {
    header: &'a PictureHeader,
    layer: &'a Layer,
    quirks: Quirks,
    layout: Layout,
    /// For the first way of quantisation.
    weights: Option<&'a Weights>,
    /// The order of levels in blocks that are not intra.
    scan: &'static [u8; 64],
    warp: Option<Warp>,
    sides: &'a [Option<Stored>; 2],
    times: Times,
    target: &'a Stored,
    canvas: Canvas,
    writer: &'a mut BandWriter<Band>,
    /// The first row that can still change.
    row: usize,
    is_done: Vec<bool>,
    motion: Vec<Motion>,
    /// The intra macroblocks around the current one.
    around: Around,
    /// Whether there are several packets, so that damage has an end.
    has_packets: bool,
    coefficients: Box<[Coefficients; 6]>,
    /// Where the blocks go that are still to be transformed.
    waiting: [Place; 6],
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
                self.predict_luma(all, place, Part::ALL, vector, way);
                self.predict_chroma(all, place, None, way.chroma(vector), way);
            }
            Mode::Four => {
                let all = Lines::all(source);
                for (block, vector) in motion.vectors.iter().enumerate() {
                    let vector = vector.map(i32::from);
                    let part = Part { across: 8 * (block % 2), down: 8 * (block / 2), ..Part::EIGHT };
                    self.predict_luma(all, place, part, vector, way);
                }
                let vector = way.chroma_of_four(&motion.vectors);
                self.predict_chroma(all, place, None, vector, way);
            }
            Mode::Fields(parities) => {
                for (field, &is_bottom) in parities.iter().enumerate() {
                    let lines = Lines::field(source, is_bottom);
                    let vector = motion.fields[field].map(i32::from);
                    if way.is_quarter {
                        // The filter sees no more than eight samples of a line.
                        for across in [0, 8] {
                            let part = Part { across, field: Some(field), ..Part::EIGHT };
                            self.predict_luma(lines, place, part, vector, way);
                        }
                    } else {
                        let part = Part { field: Some(field), ..Part::ALL };
                        self.predict_luma(lines, place, part, vector, way);
                    }
                    let vector = way.chroma_of_field(vector);
                    self.predict_chroma(lines, place, Some(field), vector, way);
                }
            }
        }
    }

    /// Predicts a part of the luma of a macroblock.
    #[inline(always)]
    fn predict_luma(
        &mut self,
        lines: Lines,
        place: (usize, usize),
        part: Part,
        vector: [i32; 2],
        way: Way,
    ) {
        let stride = self.layout.stride(0);
        let at = self.at(0, place) + part.down * stride + part.across;
        let from = (16 * place.0 + part.across, 16 * place.1 + part.down);
        let (at, step, height, from) = match part.field {
            None => (at, 1, part.size, from),
            Some(field) => (at + field * stride, 2, 8, (from.0, from.1 / 2)),
        };
        let target = Target {
            samples: &mut self.band.planes[0][at..],
            stride: step * stride,
            size: (part.size, height),
        };
        if way.is_quarter {
            predict_quarter(target, lines, from, vector, way, &mut self.room);
        } else {
            let block = HalfBlock::new(lines, 0, from, target.size, vector);
            block.predict(target, 0, way, &mut self.room);
        }
    }

    /// Predicts Cb and Cr of a macroblock, or one field of them.
    #[inline(always)]
    fn predict_chroma(
        &mut self,
        lines: Lines,
        place: (usize, usize),
        field: Option<usize>,
        vector: [i32; 2],
        way: Way,
    ) {
        let stride = self.layout.stride(1);
        let at = self.at(1, place);
        let from = (8 * place.0, 8 * place.1);
        let (at, step, height, from) = match field {
            None => (at, 1, 8, from),
            Some(field) => (at + field * stride, 2, 4, (from.0, from.1 / 2)),
        };
        let size = (8, height);
        let block = HalfBlock::new(lines, 1, from, size, vector);
        for plane in 1..3 {
            let samples = &mut self.band.planes[plane][at..];
            let target = Target { samples, stride: step * stride, size };
            block.predict(target, plane, way, &mut self.room);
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
            let has_before = self.sides[0].is_some();
            if has_before && self.is_done[numbers.clone()].contains(&false) {
                self.conceal();
            }
            let at = (self.row - self.canvas.first_row) * across;
            self.canvas.band.motion[at..at + across].copy_from_slice(&self.motion[numbers]);
            self.row += 1;
            let is_last = self.row == self.layout.rows;
            if is_last && !has_before {
                self.conceal_from_sides();
            }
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

    /// Decodes the macroblocks of a packet, up to the one with number `end`.
    fn packet(&mut self, packet: &Packet, end: usize, data: &[u8]) -> Parsed<()> {
        // Only what comes before the next packet.
        let data = &data[packet.start / 8..packet.end.div_ceil(8)];
        let bits = &mut Bits::new(data);
        if !packet.start.is_multiple_of(8) {
            bits.read(packet.start as u32 % 8);
        }
        let mut reader = Reader {
            header: self.header,
            layer: self.layer,
            times: self.times,
            warp: self.warp,
            scale: packet.scale,
            first: packet.first,
            predictors: Default::default(),
        };
        let numbers = packet.first..end;
        let is_b = self.header.kind == PictureKind::Bidirectional;
        if self.layer.is_partitioned && !is_b {
            return self.partitions(&mut reader, bits, numbers);
        }
        let numbers = if self.has_packets {
            packet.first..self.end_of(reader.clone(), *bits, numbers)?
        } else {
            numbers
        };
        if is_b {
            return self.bidirectional(&mut reader, bits, numbers);
        }
        let across = self.layout.across;
        let mut place = self.place(numbers.start);
        for number in numbers {
            self.wrap(&mut place);
            let new = reader.read(bits, &mut self.motion, place, across)?;
            match (self.layer.is_short, new.is_intra) {
                (true, _) => self.put(bits, &ShortCodes, &new, place, packet.first)?,
                (_, true) => self.put(bits, &tables::INTRA, &new, place, packet.first)?,
                _ => self.put(bits, &tables::OTHER, &new, place, packet.first)?,
            }
            if bits.is_overrun() {
                return Err(Damaged);
            }
            self.is_done[number] = true;
            place.0 += 1;
        }
        Ok(())
    }

    /// The column and the row of the macroblock with this number.
    fn place(&self, number: usize) -> (usize, usize) {
        (number % self.layout.across, number / self.layout.across)
    }

    /// Goes to the next row if `place` is behind the end of one. No row before it
    /// changes any more.
    #[inline(always)]
    fn wrap(&mut self, place: &mut (usize, usize)) {
        if place.0 == self.layout.across {
            *place = (0, place.1 + 1);
            self.finish_rows(place.1);
        }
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
        let mut place = self.place(numbers.start);
        let mut others = other.motion(place.1);
        for number in numbers {
            self.wrap(&mut place);
            if place.0 == 0 {
                reader.predictors = Default::default();
                others = other.motion(place.1);
            }
            let new = reader.read_bidirectional(bits, &others[place.0])?;
            self.put(bits, &tables::OTHER, &new, place, first)?;
            if bits.is_overrun() {
                return Err(Damaged);
            }
            self.is_done[number] = true;
            place.0 += 1;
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
        // From here on the vectors are known to be right, and in an intra picture
        // the DCs. So a macroblock whose levels are lost still has those.
        let mut is_right = true;
        let mut known = 0;
        for (new, kind_code) in &mut parsed {
            if reader.read_second(bits, new, *kind_code).is_err() || bits.is_overrun() {
                is_right = false;
                break;
            }
            known += 1;
        }
        is_right = is_right && !(self.has_packets && self.has_broken_levels(*bits, &parsed));
        let is_intra = self.header.kind == PictureKind::Intra;
        let mut place = self.place(numbers.start);
        for (i, (number, (new, _))) in numbers.zip(&mut parsed).enumerate() {
            self.wrap(&mut place);
            if is_right {
                let result = match (self.layer.has_reversible_codes, new.is_intra) {
                    (true, true) => {
                        self.put(bits, &*REVERSIBLE_INTRA, new, place, reader.first)
                    }
                    (true, false) => {
                        self.put(bits, &*REVERSIBLE_OTHER, new, place, reader.first)
                    }
                    (_, true) => self.put(bits, &tables::INTRA, new, place, reader.first),
                    _ => self.put(bits, &tables::OTHER, new, place, reader.first),
                };
                is_right = result.is_ok() && !bits.is_overrun();
            }
            if is_right {
                self.is_done[number] = true;
            } else if !new.is_intra || new.has_dc_codes && (is_intra || i < known) {
                (new.pattern, new.has_prediction) = (0, false);
                self.put(bits, &tables::INTRA, new, place, reader.first)?;
                self.is_done[number] = true;
                self.missing += 1;
            }
            place.0 += 1;
        }
        Ok(())
    }

    /// Predicts a macroblock and adds its blocks, which are read from `bits`.
    #[inline(always)]
    fn put(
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
        self.compensate(new, place);
        if new.pattern == 0 {
            return Ok(());
        }
        let spots = Spots::new(&self.canvas, place, new.has_field_blocks);
        let mut count = 0;
        for block in 0..6 {
            if new.pattern >> (5 - block) & 1 == 0 {
                continue;
            }
            let out = &mut self.coefficients[block];
            let is_flat = read_other(0, bits, codes, self.scan, self.weights, new.scale, out);
            match is_flat {
                Ok(is_flat) => self.put_or_wait::<false>(spots.of(block), is_flat, &mut count),
                Err(Damaged) => {
                    self.coefficients.fill([0; 64]);
                    return Err(Damaged);
                }
            }
        }
        self.put_waiting::<false>(count);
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
        let mut way = self.way();
        for (source, motion) in self.sides.iter().zip(&new.motion) {
            if let (Some(source), Some(motion)) = (source, motion) {
                self.canvas.compensate(source, place, motion, way);
                way.is_second = true;
            }
        }
    }

    /// How the pictures around this one are used, for a first prediction.
    fn way(&self) -> Way {
        Way {
            is_quarter: self.layer.has_quarter_samples,
            chroma: self.quirks.chroma,
            rounds_down: self.header.rounds_down,
            is_second: false,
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
        let number = row * self.layout.across + x;
        let is_short = self.layer.is_short;
        let spots = Spots::new(&self.canvas, (x, row), new.has_field_blocks);
        let rules = Rules::new(
            self.weights,
            new.scale,
            new.has_prediction,
            self.header.has_alternate_scan,
        );
        if !is_short {
            self.around.start(number, x, first);
        }
        let mut count = 0;
        for block in 0..6 {
            let codes = (new.pattern >> (5 - block) & 1 != 0).then_some(codes);
            let result = if is_short {
                self.read_short_block(bits, codes, new.scale, block)
            } else {
                let dc = if !new.has_dc_codes {
                    Ok(None)
                } else if self.layer.is_partitioned {
                    Ok(Some(i32::from(new.dc[block])))
                } else {
                    read_dc_difference(bits, block > 3).map(Some)
                };
                let out = &mut self.coefficients[block];
                dc.and_then(|dc| rules.read(bits, codes, &mut self.around, block, dc, out))
            };
            match result {
                Ok(is_flat) => self.put_or_wait::<true>(spots.of(block), is_flat, &mut count),
                Err(Damaged) => {
                    self.coefficients.fill([0; 64]);
                    return Err(Damaged);
                }
            }
        }
        self.put_waiting::<true>(count);
        if !is_short {
            self.around.finish(number, new.scale);
        }
        Ok(())
    }

    /// Reads an intra block of video with a short header, which is predicted
    /// from nothing. Without `codes` it has only a DC.
    fn read_short_block(
        &mut self,
        bits: &mut Bits,
        codes: Option<&impl LevelCodes>,
        scale: i32,
        block: usize,
    ) -> Parsed<bool> {
        let dc = match bits.read(8) as i16 {
            0 | 128 => return Err(Damaged),
            // 255 stands for 128, which would look like a start code.
            255 => 128,
            dc => dc,
        };
        let out = &mut self.coefficients[block];
        let mut is_flat = true;
        if let Some(codes) = codes {
            is_flat = read_other(1, bits, codes, self.scan, None, scale, out)?;
        }
        out[0] = 8 * dc;
        Ok(is_flat)
    }

    /// Puts a block with one value for all samples, or notes where another one
    /// goes.
    #[inline(always)]
    fn put_or_wait<const IS_INTRA: bool>(&mut self, place: Place, is_flat: bool, count: &mut usize) {
        if !is_flat {
            self.waiting[*count] = place;
            *count += 1;
            return;
        }
        let block = &mut self.coefficients[place.block];
        let dc = i32::from(std::mem::take(&mut block[0]));
        block[63] = 0;
        let samples = &mut self.canvas.band.planes[place.plane][place.at..];
        dct::put_flat(samples, place.step, (dc + 4) >> 3, IS_INTRA);
    }

    /// Transforms the blocks whose places were noted.
    #[inline(always)]
    fn put_waiting<const IS_INTRA: bool>(&mut self, count: usize) {
        if count > 0 {
            let [y, cb, cr] = &mut self.canvas.band.planes;
            let planes = &mut [&mut y[..], &mut cb[..], &mut cr[..]];
            let places = &self.waiting[..count];
            dct::put_blocks::<IS_INTRA>(&mut self.coefficients[..], places, planes);
        }
    }
}

/// Where the blocks of a macroblock go.
struct Spots {
    /// The first sample of each luma block, and how far it is to the next line.
    luma: [usize; 4],
    luma_step: usize,
    chroma: usize,
    chroma_step: usize,
}

impl Spots {
    #[inline(always)]
    fn new(canvas: &Canvas, place: (usize, usize), has_field_blocks: bool) -> Self {
        let stride = canvas.layout.stride(0);
        let first = canvas.at(0, place);
        let (lower, luma_step) =
            if has_field_blocks { (stride, 2 * stride) } else { (8 * stride, stride) };
        Self {
            luma: [first, first + 8, first + lower, first + lower + 8],
            luma_step,
            chroma: canvas.at(1, place),
            chroma_step: canvas.layout.stride(1),
        }
    }

    #[inline(always)]
    fn of(&self, block: usize) -> Place {
        match self.luma.get(block) {
            Some(&at) => Place { block, plane: 0, at, step: self.luma_step },
            None => Place { block, plane: block - 3, at: self.chroma, step: self.chroma_step },
        }
    }
}
