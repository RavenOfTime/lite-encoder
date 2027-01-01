//! One picture: its slices, their macroblocks, and what is missing. ITU-T
//! H.262, 6.2.4 to 6.2.6 and 7.2 to 7.6.

use std::ops::Range;
use std::sync::Arc;

use super::bits::Bits;
use super::dct::{self, Coefficients, Place, Shape};
use super::header::{Matrices, PictureHeader, PictureKind, Structure};
use super::motion::{predict, Move, Vector};
use super::output::Rows;
use super::picture::{Band, FrameLines, Layout, Lines, Room, Sizes, Source, LARGEST};
use super::tables::{self, kind, Codes, CoefficientCodes, Step};
use crate::codec::frame_threads::{BandWriter, Stop};
use crate::Error;

/// The stream says something that no encoder would.
struct Damaged;

type Parsed<T> = Result<T, Damaged>;

/// The coded data of a slice.
#[derive(Debug, Clone, Copy)]
pub struct SliceData {
    /// The row of macroblocks it begins in.
    pub row: usize,
    /// Where its data is, behind the start code.
    pub start: usize,
    pub end: usize,
}

/// What a picture is predicted from in one direction.
#[derive(Debug, Clone)]
pub struct Side {
    /// Only for frames.
    pub frame: Option<FrameLines>,
    pub fields: [Lines; 2],
}

/// Everything that decoding one picture needs.
pub struct PictureJob {
    pub header: PictureHeader,
    pub layout: Layout,
    pub matrices: Arc<Matrices>,
    pub data: Arc<[u8]>,
    /// Sorted by row.
    pub slices: Vec<SliceData>,
    /// Forward and backward. An intra picture can have the first one too, for
    /// macroblocks that are missing.
    pub sides: [Option<Side>; 2],
    pub sizes: Sizes,
    /// What publishes the rows. `None` if nothing is predicted from this
    /// picture.
    pub writer: Option<BandWriter<Band>>,
}

impl PictureJob {
    /// Decodes the picture, publishes its rows and copies them to `rows`, if
    /// there is something for either. Returns how many macroblocks were
    /// missing, which are then as in the picture before.
    pub fn run(self, rows: Option<&mut Rows>, stop: &Stop) -> Result<u32, Error> {
        let Self { header, layout, matrices, data, slices, sides, sizes, mut writer } = self;
        let spare = writer.as_ref().and_then(BandWriter::spare);
        let band = Band::any(&layout, sizes.rows_in(0), spare);
        let mut picture = Picture {
            rules: Rules::new(&header, &matrices, &layout),
            header: &header,
            layout,
            sides: &sides,
            sizes,
            canvas: Canvas { band, number: 0, first_row: 0, layout, room: [0; LARGEST * LARGEST] },
            writer: writer.as_mut(),
            rows,
            row: 0,
            has_row: vec![false; layout.across],
            missing: 0,
        };
        let mut state = State::new(&header);
        for slice in slices {
            stop.check()?;
            // The end of a slice can lie in a later row, but only in MPEG-1.
            if slice.row < picture.row || slice.row >= sizes.rows {
                continue;
            }
            picture.finish_rows(slice.row);
            // Whatever is wrong in a slice, the next one starts afresh.
            if picture.slice(&mut state, &data[slice.start..slice.end]).is_err() {
                // Blocks of the last macroblock that were not transformed.
                *state.coefficients = [[0; 64]; 8];
            }
        }
        picture.finish_rows(sizes.rows);
        Ok(picture.missing)
    }
}

/// Where a block of a macroblock goes: its plane, how far its first sample is
/// from that of the macroblock, and how far it is to its next line.
#[derive(Debug, Clone, Copy, Default)]
struct Position {
    plane: usize,
    offset: usize,
    step: usize,
}

impl Position {
    /// The positions of all blocks, first for blocks that have the lines of the
    /// frame and then for those with the lines of one field each.
    fn all(layout: &Layout) -> [[Self; 8]; 2] {
        let position = |has_field_blocks: bool, block: usize| {
            let plane = if block < 4 { 0 } else { 1 + block % 2 };
            let stride = layout.stride(plane);
            // How far down the block is, in halves of the macroblock.
            let down = if block < 4 { block / 2 } else { (block - 4) / 2 };
            let is_field = has_field_blocks && layout.lines_per_row(plane) == 16;
            let (line, step) = if is_field { (down, 2) } else { (8 * down, 1) };
            let across = if block < 4 { block % 2 * 8 } else { 0 };
            Self { plane, offset: line * stride + across, step: step * stride }
        };
        [false, true].map(|is_field| std::array::from_fn(|block| position(is_field, block)))
    }
}

/// What becomes of one level of a block.
#[derive(Debug, Clone, Copy)]
struct Entry {
    /// Its place in the [`Coefficients`].
    to: u8,
    weight: u8,
}

/// How the levels of blocks are read and scaled.
struct Rules {
    /// Where each coefficient of the stream goes and what it is multiplied by,
    /// for intra blocks and others, for luma and chroma.
    entries: [[[Entry; 64]; 2]; 2],
    /// The codes of intra blocks.
    intra_codes: &'static CoefficientCodes,
    /// What the DC is multiplied by, and what it is predicted from at first.
    dc_scale: i32,
    dc_start: i32,
    positions: [[Position; 8]; 2],
}

impl Rules {
    fn new(header: &PictureHeader, matrices: &Matrices, layout: &Layout) -> Self {
        let scan = if header.has_alternate_scan { tables::ALTERNATE } else { tables::ZIGZAG };
        // The transform wants columns where the matrices have rows.
        let entries = |matrix: &[u8; 64]| {
            scan.map(|place| Entry {
                to: place % 8 * 8 + place / 8,
                weight: matrix[usize::from(place)],
            })
        };
        Self {
            entries: [
                [entries(&matrices.intra[0]), entries(&matrices.intra[1])],
                [entries(&matrices.other[0]), entries(&matrices.other[1])],
            ],
            intra_codes: match header.has_intra_codes {
                true => &tables::ONE_INTRA,
                false => &tables::ZERO_INTRA,
            },
            dc_scale: 8 >> header.dc_precision,
            dc_start: 128 << header.dc_precision,
            positions: Position::all(layout),
        }
    }
}

/// What one macroblock leaves behind for the next.
struct State {
    /// The vectors that others are coded against: first and second of a
    /// macroblock, each forward and backward.
    predictors: [[Vector; 2]; 2],
    dc: [i32; 3],
    /// Double the scale of MPEG-1.
    scale: i32,
    /// `kind::FORWARD` and `kind::BACKWARD` as the last macroblock had them.
    directions: u8,
    coefficients: Box<[Coefficients; 8]>,
    types: &'static Codes<64>,
}

impl State {
    fn new(header: &PictureHeader) -> Self {
        Self {
            predictors: Default::default(),
            dc: [0; 3],
            scale: 0,
            directions: 0,
            coefficients: Box::new([[0; 64]; 8]),
            types: match header.kind {
                PictureKind::Intra | PictureKind::DcOnly => &tables::TYPE_I,
                PictureKind::Predicted => &tables::TYPE_P,
                PictureKind::Bidirectional => &tables::TYPE_B,
            },
        }
    }
}

/// A picture while it is decoded.
struct Picture<'a> {
    header: &'a PictureHeader,
    layout: Layout,
    rules: Rules,
    sides: &'a [Option<Side>; 2],
    sizes: Sizes,
    canvas: Canvas,
    writer: Option<&'a mut BandWriter<Band>>,
    rows: Option<&'a mut Rows>,
    /// The first row that can still change.
    row: usize,
    /// Which of its macroblocks are done.
    has_row: Vec<bool>,
    missing: u32,
}

/// The band that is being filled.
struct Canvas {
    band: Band,
    /// Which of the picture's bands it is.
    number: usize,
    /// The row of macroblocks at its front, which can be one of the band
    /// before.
    first_row: usize,
    layout: Layout,
    room: Room,
}

/// The lines of a macroblock that one prediction is for.
#[derive(Clone, Copy)]
enum Part {
    /// All of them.
    Whole,
    /// Those of one field of a frame.
    Field(usize),
    /// The upper (0) or lower (1) half in a field.
    Half(usize),
}

impl Canvas {
    /// Where the first sample of a macroblock is in its plane.
    #[inline(always)]
    fn at(&self, plane: usize, (x, row): (usize, usize)) -> usize {
        let layout = &self.layout;
        let line = (row - self.first_row) * layout.lines_per_row(plane);
        line * layout.stride(plane) + x * if plane == 0 { 16 } else { 8 }
    }

    /// Predicts all three planes of a macroblock, or a part of them. With
    /// `is_second` the result is the mean of this and what is there already.
    #[inline(always)]
    fn compensate(
        &mut self,
        source: &impl Source,
        place: (usize, usize),
        part: Part,
        vector: Vector,
        is_second: bool,
    ) {
        if is_second {
            self.compensate_all::<true>(source, place, part, vector);
        } else {
            self.compensate_all::<false>(source, place, part, vector);
        }
    }

    fn compensate_all<const SECOND: bool>(
        &mut self,
        source: &impl Source,
        place: (usize, usize),
        part: Part,
        vector: Vector,
    ) {
        self.compensate_planes::<16, SECOND>(0..1, source, place, part, vector);
        // Chroma vectors are rounded towards zero, 7.6.3.7.
        let down = if self.layout.has_all_chroma_lines { vector[1] } else { vector[1] / 2 };
        self.compensate_planes::<8, SECOND>(1..3, source, place, part, [vector[0] / 2, down]);
    }

    /// Predicts blocks `WIDTH` across at the same place of some planes, which
    /// all have the same size.
    #[inline(always)]
    fn compensate_planes<const WIDTH: usize, const SECOND: bool>(
        &mut self,
        planes: Range<usize>,
        source: &impl Source,
        (x, row): (usize, usize),
        part: Part,
        vector: Vector,
    ) {
        let first = planes.start;
        let lines = self.layout.lines_per_row(first);
        let stride = self.layout.stride(first);
        let (height, skipped, step, y) = match part {
            Part::Whole => (lines, 0, 1, row * lines),
            Part::Field(parity) => (lines / 2, parity, 2, row * lines / 2),
            Part::Half(half) => (lines / 2, half * lines / 2, 1, row * lines + half * lines / 2),
        };
        let at = self.at(first, (x, row)) + skipped * stride;
        let halves = vector.map(|part| part & 1 != 0);
        let from = ((x * WIDTH) as i32 + (vector[0] >> 1), y as i32 + (vector[1] >> 1));
        let size = (WIDTH + usize::from(halves[0]), height + usize::from(halves[1]));
        let found = source.find(first, stride, from, size);
        for plane in planes {
            let (from, from_step) = match found {
                Some((band, at, step)) => (&band.planes[plane][at..], step),
                None => {
                    source.gather(plane, stride, from, size, &mut self.room);
                    (&self.room[..], LARGEST)
                }
            };
            let to = &mut self.band.planes[plane][at..];
            let to_step = step * stride;
            predict::<WIDTH, SECOND>(Move { to, to_step, from, step: from_step, height, halves });
        }
    }
}

impl Picture<'_> {
    /// Fills in what is missing in the rows before `row`, and publishes them.
    fn finish_rows(&mut self, row: usize) {
        while self.row < row.min(self.sizes.rows) {
            if self.has_row.contains(&false) {
                self.conceal();
            }
            self.has_row.fill(false);
            if let Some(rows) = &mut self.rows {
                rows.take(&self.canvas.band, self.row - self.canvas.first_row);
            }
            self.row += 1;
            if self.sizes.is_band_full(self.row) {
                self.next_band();
            }
        }
    }

    /// Publishes the band that is full, and goes on with an empty one.
    fn next_band(&mut self) {
        let canvas = &mut self.canvas;
        canvas.number += 1;
        canvas.first_row = self.row;
        // Without anyone to read it, the same band will do.
        let Some(writer) = &mut self.writer else { return };
        let rows = self.sizes.rows_in(canvas.number);
        if rows == 0 {
            let nothing = Band { planes: Default::default() };
            writer.publish(std::mem::replace(&mut canvas.band, nothing));
            return;
        }
        let repeated = self.sizes.repeated(canvas.number);
        let mut next = Band::any(&self.layout, repeated + rows, writer.spare());
        next.repeat_last_row(&self.layout, &canvas.band);
        canvas.first_row -= repeated;
        writer.publish(std::mem::replace(&mut canvas.band, next));
    }

    /// Fills in the macroblocks that this row has not got.
    #[cold]
    fn conceal(&mut self) {
        for x in 0..self.layout.across {
            if self.has_row[x] {
                continue;
            }
            self.missing += 1;
            if self.sides[0].is_some() {
                self.copy((x, self.row));
                continue;
            }
            for plane in 0..3 {
                let at = self.canvas.at(plane, (x, self.row));
                let width = if plane == 0 { 16 } else { 8 };
                let lines = self.canvas.band.planes[plane][at..].chunks_mut(self.layout.stride(plane));
                for line in lines.take(self.layout.lines_per_row(plane)) {
                    line[..width].fill(128);
                }
            }
        }
    }

    /// A macroblock as it was in the picture before.
    fn copy(&mut self, place: (usize, usize)) {
        self.predict_all(place, 0, [0, 0], false);
    }

    /// Predicts a macroblock with one vector: from the frame, or in a field
    /// from the field with the same lines.
    fn predict_all(&mut self, place: (usize, usize), direction: usize, vector: Vector, is_second: bool) {
        let Some(side) = &self.sides[direction] else { return };
        match (self.header.structure, &side.frame) {
            (Structure::Frame, Some(frame)) => {
                self.canvas.compensate(frame, place, Part::Whole, vector, is_second);
            }
            (Structure::Field(parity), _) => {
                let field = &side.fields[parity];
                self.canvas.compensate(field, place, Part::Whole, vector, is_second);
            }
            (Structure::Frame, None) => {}
        }
    }

    fn slice(&mut self, state: &mut State, data: &[u8]) -> Parsed<()> {
        let mut bits = Bits::new(data);
        if self.layout.height > 2800 && !self.header.is_mpeg1 {
            // The rows above 175, which `SliceData::row` has already.
            bits.read(3);
        }
        state.scale = self.scale(bits.read(5));
        while bits.flag() {
            bits.read(8);
            if bits.is_overrun() {
                return Err(Damaged);
            }
        }
        state.predictors = Default::default();
        state.dc = [self.rules.dc_start; 3];
        state.directions = 0;
        let mut x = 0;
        let mut is_first = true;
        loop {
            let mut increment = read_increment(&mut bits)?;
            if is_first {
                x = increment - 1;
                is_first = false;
            } else {
                x += 1;
                while increment > 1 {
                    let place = self.place(&mut x)?;
                    self.skipped(state, place)?;
                    x += 1;
                    increment -= 1;
                }
            }
            let place = self.place(&mut x)?;
            self.macroblock(state, &mut bits, place)?;
            if bits.is_overrun() {
                return Err(Damaged);
            }
            self.has_row[place.0] = true;
            if bits.peek(23) == 0 {
                return Ok(());
            }
        }
    }

    /// The scale for a code of five bits.
    fn scale(&self, code: u32) -> i32 {
        if self.header.has_non_linear_scale {
            i32::from(tables::NON_LINEAR_SCALE[code as usize & 31])
        } else {
            2 * code as i32
        }
    }

    /// Where a macroblock is. Slices of MPEG-1 can go on in the next row.
    #[inline(always)]
    fn place(&mut self, x: &mut usize) -> Parsed<(usize, usize)> {
        while *x >= self.layout.across {
            if !self.header.is_mpeg1 || self.row + 1 >= self.sizes.rows {
                return Err(Damaged);
            }
            *x -= self.layout.across;
            self.finish_rows(self.row + 1);
        }
        Ok((*x, self.row))
    }

    /// A macroblock of which nothing is coded, 7.6.6.
    fn skipped(&mut self, state: &mut State, place: (usize, usize)) -> Parsed<()> {
        state.dc = [self.rules.dc_start; 3];
        match self.header.kind {
            PictureKind::Intra | PictureKind::DcOnly => return Err(Damaged),
            PictureKind::Predicted => {
                state.predictors = Default::default();
                self.copy(place);
            }
            PictureKind::Bidirectional => {
                if state.directions == 0 {
                    return Err(Damaged);
                }
                self.predict_whole(state, place, state.directions);
            }
        }
        self.has_row[place.0] = true;
        Ok(())
    }

    /// Predicts a macroblock with the first vector of each direction it has.
    fn predict_whole(&mut self, state: &State, place: (usize, usize), directions: u8) {
        let mut is_second = false;
        for direction in 0..2 {
            if directions & kind::FORWARD << direction != 0 {
                let vector = self.sized(state.predictors[0][direction], direction);
                self.predict_all(place, direction, vector, is_second);
                is_second = true;
            }
        }
    }

    /// A vector in half samples.
    fn sized(&self, vector: Vector, direction: usize) -> Vector {
        if self.header.is_full_pel[direction] { vector.map(|part| 2 * part) } else { vector }
    }

    #[inline(always)]
    fn macroblock(
        &mut self,
        state: &mut State,
        bits: &mut Bits,
        place: (usize, usize),
    ) -> Parsed<()> {
        let header = self.header;
        let (kind, length) = state.types.find(bits.peek(6)).ok_or(Damaged)?;
        bits.skip(length);
        let is_intra = kind & kind::INTRA != 0;
        let is_frame = header.structure == Structure::Frame;
        let directions = kind & (kind::FORWARD | kind::BACKWARD);
        // Without this, a frame is predicted as a frame and a field as a field.
        let motion_type = match (directions, is_frame) {
            (0, _) => None,
            (_, true) if header.is_frame_only => None,
            _ => Some(bits.read(2)),
        };
        let has_field_blocks = is_frame
            && !header.is_frame_only
            && kind & (kind::INTRA | kind::PATTERN) != 0
            && bits.flag();
        if kind & kind::QUANT != 0 {
            state.scale = self.scale(bits.read(5));
        }
        if is_intra {
            if header.has_concealment_vectors {
                if !is_frame {
                    bits.read(1);
                }
                state.predictors[0][0] = self.vector(bits, state.predictors[0][0], 0, None)?;
                state.predictors[1][0] = state.predictors[0][0];
                bits.read(1);
            } else {
                state.predictors = Default::default();
            }
        } else {
            state.dc = [self.rules.dc_start; 3];
            if directions == 0 {
                // Only in P pictures, 7.6.3.5.
                state.predictors = Default::default();
                self.copy(place);
            } else {
                self.inter(state, bits, place, directions, motion_type)?;
            }
        }
        // Also where a skipped macroblock takes its directions from.
        state.directions = directions;

        let chroma = if self.layout.has_all_chroma_lines { 4 } else { 2 };
        let coded = if is_intra {
            0xff
        } else if kind & kind::PATTERN != 0 {
            let (pattern, length) = tables::BLOCK_PATTERN.find(bits.peek(9)).ok_or(Damaged)?;
            bits.skip(length);
            // Block 0 becomes the lowest bit.
            let mut coded = u32::from(pattern).reverse_bits() >> 26;
            if chroma == 4 {
                let more = bits.read(2);
                coded |= (more >> 1 | (more & 1) << 1) << 6;
            }
            coded
        } else {
            return Ok(());
        };
        let positions = &self.rules.positions[usize::from(has_field_blocks)];
        // Where the macroblock is in luma and in chroma.
        let origins = [0, 1].map(|plane| self.canvas.at(plane, place));
        let mut places = Places::default();
        let mut left = coded & ((1 << (4 + chroma)) - 1);
        while left != 0 {
            let block = left.trailing_zeros() as usize;
            left &= left - 1;
            let Position { plane, offset, step } = positions[block & 7];
            let content = self.block(state, bits, block, plane, is_intra)?;
            let at = origins[usize::from(plane > 0)] + offset;
            if let Content::Of(shape) = content {
                places.push((Place { block, plane, at, step }, shape));
            } else {
                let dc = i32::from(std::mem::take(&mut state.coefficients[block][0]));
                state.coefficients[block][63] = 0;
                let samples = &mut self.canvas.band.planes[plane][at..];
                dct::put_flat(samples, step, (dc + 4) >> 3, is_intra);
            }
        }
        if places.count > 0 {
            let [y, cb, cr] = &mut self.canvas.band.planes;
            let planes = &mut [&mut y[..], &mut cb[..], &mut cr[..]];
            let coefficients = &mut state.coefficients[..];
            if is_intra {
                dct::put_blocks::<true>(coefficients, places.all(), planes);
            } else {
                dct::put_blocks::<false>(coefficients, places.all(), planes);
            }
        }
        if header.kind == PictureKind::DcOnly && !bits.flag() {
            return Err(Damaged);
        }
        Ok(())
    }

    /// Reads the vectors of a macroblock, 6.2.5.2 and 7.6.3, and predicts it.
    #[inline(always)]
    fn inter(
        &mut self,
        state: &mut State,
        bits: &mut Bits,
        place: (usize, usize),
        directions: u8,
        motion_type: Option<u32>,
    ) -> Parsed<()> {
        let is_frame = self.header.structure == Structure::Frame;
        let mut is_second = false;
        for direction in 0..2 {
            if directions & kind::FORWARD << direction == 0 {
                continue;
            }
            match (is_frame, motion_type) {
                (true, None | Some(2)) => {
                    let old = state.predictors[0][direction];
                    let vector = self.vector(bits, old, direction, None)?;
                    state.predictors[0][direction] = vector;
                    state.predictors[1][direction] = vector;
                    let vector = self.sized(vector, direction);
                    self.predict_all(place, direction, vector, is_second);
                }
                (true, Some(1)) => {
                    for parity in 0..2 {
                        let field = bits.read(1) as usize;
                        let old = state.predictors[parity][direction];
                        let vector = self.field_vector(bits, old, direction, None)?;
                        state.predictors[parity][direction] = [vector[0], 2 * vector[1]];
                        let Some(side) = &self.sides[direction] else { return Err(Damaged) };
                        let part = Part::Field(parity);
                        self.canvas.compensate(&side.fields[field], place, part, vector, is_second);
                    }
                }
                (false, Some(1)) => {
                    let field = bits.read(1) as usize;
                    let old = state.predictors[0][direction];
                    let vector = self.vector(bits, old, direction, None)?;
                    state.predictors[0][direction] = vector;
                    state.predictors[1][direction] = vector;
                    let Some(side) = &self.sides[direction] else { return Err(Damaged) };
                    let source = &side.fields[field];
                    self.canvas.compensate(source, place, Part::Whole, vector, is_second);
                }
                (false, Some(2)) => {
                    for half in 0..2 {
                        let field = bits.read(1) as usize;
                        let old = state.predictors[half][direction];
                        let vector = self.vector(bits, old, direction, None)?;
                        state.predictors[half][direction] = vector;
                        let Some(side) = &self.sides[direction] else { return Err(Damaged) };
                        let part = Part::Half(half);
                        self.canvas.compensate(&side.fields[field], place, part, vector, is_second);
                    }
                }
                (_, Some(3)) if directions == kind::FORWARD => {
                    *bits = self.dual_prime(state, *bits, place)?;
                }
                _ => return Err(Damaged),
            }
            is_second = true;
        }
        Ok(())
    }

    /// Two predictions from one vector and a small difference, 7.6.3.6. Returns
    /// what is behind them.
    fn dual_prime<'b>(
        &mut self,
        state: &mut State,
        mut bits: Bits<'b>,
        place: (usize, usize),
    ) -> Parsed<Bits<'b>> {
        let mut difference = [0; 2];
        let old = state.predictors[0][0];
        let Some(side) = &self.sides[0] else { return Err(Damaged) };
        // The vector for the other field: `fields` is how far away that is.
        let other = |vector: Vector, difference: Vector, fields: i32, shift: i32| -> Vector {
            let scaled = vector.map(|part| {
                let part = part * fields;
                // Half away from zero.
                (part + i32::from(part > 0)) >> 1
            });
            [scaled[0] + difference[0], scaled[1] + shift + difference[1]]
        };
        match self.header.structure {
            Structure::Frame => {
                let vector = self.field_vector(&mut bits, old, 0, Some(&mut difference))?;
                state.predictors[0][0] = [vector[0], 2 * vector[1]];
                for parity in 0..2 {
                    let is_first_field = (parity == 0) == self.header.top_field_first;
                    let (fields, shift) =
                        (if is_first_field { 1 } else { 3 }, if parity == 0 { -1 } else { 1 });
                    let part = Part::Field(parity);
                    let canvas = &mut self.canvas;
                    canvas.compensate(&side.fields[parity], place, part, vector, false);
                    let vector = other(vector, difference, fields, shift);
                    canvas.compensate(&side.fields[1 - parity], place, part, vector, true);
                }
            }
            Structure::Field(parity) => {
                let vector = self.vector(&mut bits, old, 0, Some(&mut difference))?;
                state.predictors[0][0] = vector;
                let shift = if parity == 0 { -1 } else { 1 };
                let canvas = &mut self.canvas;
                canvas.compensate(&side.fields[parity], place, Part::Whole, vector, false);
                let vector = other(vector, difference, 1, shift);
                canvas.compensate(&side.fields[1 - parity], place, Part::Whole, vector, true);
            }
        }
        state.predictors[1][0] = state.predictors[0][0];
        Ok(bits)
    }

    /// The vector of a field in a frame. The predictors count lines of the
    /// frame.
    fn field_vector(
        &self,
        bits: &mut Bits,
        old: Vector,
        direction: usize,
        difference: Option<&mut Vector>,
    ) -> Parsed<Vector> {
        self.vector(bits, [old[0], old[1] >> 1], direction, difference)
    }

    /// Reads a vector that is coded against `old`, 7.6.3.1.
    #[inline(always)]
    fn vector(
        &self,
        bits: &mut Bits,
        old: Vector,
        direction: usize,
        mut difference: Option<&mut Vector>,
    ) -> Parsed<Vector> {
        let mut vector = [0; 2];
        for part in 0..2 {
            let code = self.header.f_code[direction][part];
            vector[part] = read_vector_part(bits, old[part], code)?;
            if let Some(difference) = &mut difference {
                difference[part] = match bits.flag() {
                    false => 0,
                    true => 1 - 2 * bits.read(1) as i32,
                };
            }
        }
        Ok(vector)
    }

    /// Reads a block into its coefficients.
    #[inline(always)]
    fn block(
        &self,
        state: &mut State,
        bits: &mut Bits,
        block: usize,
        plane: usize,
        is_intra: bool,
    ) -> Parsed<Content> {
        let rules = &self.rules;
        let out = &mut state.coefficients[block];
        let is_chroma = usize::from(plane > 0);
        let levels = Levels {
            entries: &rules.entries[usize::from(!is_intra)][is_chroma],
            scale: state.scale,
        };
        let is_done = if is_intra {
            let dc = &mut state.dc[plane];
            // More than a valid stream needs, and less than overflows.
            *dc = (*dc + read_dc_difference(bits, plane > 0)?).clamp(-4096, 4095);
            let dc = *dc * rules.dc_scale;
            out[0] = dc.clamp(-2048, 2047) as i16;
            match (self.header.kind, self.header.is_mpeg1) {
                (PictureKind::DcOnly, _) => Ok(Content::Flat),
                (_, true) => levels.read::<true, true>(bits, &tables::ZERO_INTRA, out),
                (_, false) => levels.read::<true, false>(bits, rules.intra_codes, out),
            }
        } else if self.header.is_mpeg1 {
            levels.read::<false, true>(bits, &tables::ZERO, out)
        } else {
            levels.read::<false, false>(bits, &tables::ZERO, out)
        };
        if is_done.is_err() {
            *out = [0; 64];
        }
        is_done
    }
}

/// The blocks of a macroblock that go through the transform.
#[derive(Default)]
struct Places {
    places: [(Place, Shape); 8],
    count: usize,
}

impl Places {
    #[inline(always)]
    fn push(&mut self, place: (Place, Shape)) {
        self.places[self.count & 7] = place;
        self.count += 1;
    }

    fn all(&self) -> &[(Place, Shape)] {
        &self.places[..self.count]
    }
}

/// How many macroblocks further the next one is, 6.3.16.
#[inline(always)]
fn read_increment(bits: &mut Bits) -> Parsed<usize> {
    let mut sum = 0;
    loop {
        let (value, length) = tables::ADDRESS_INCREMENT.find(bits.peek(11)).ok_or(Damaged)?;
        bits.skip(length);
        match value {
            tables::ESCAPE => sum += 33,
            tables::STUFFING => {}
            value => return Ok(sum + usize::from(value)),
        }
    }
}

/// Reads one part of a vector and adds it to `old`, 7.6.3.1.
#[inline(always)]
fn read_vector_part(bits: &mut Bits, old: i32, f_code: u8) -> Parsed<i32> {
    // The code, its sign, and as many bits as `f_code` says.
    bits.need(11 + 14);
    let (code, length) = tables::MOTION.find((bits.window() >> 54) as u32).ok_or(Damaged)?;
    bits.skip(length);
    if code == 0 {
        return Ok(old);
    }
    let is_negative = bits.flag();
    let more_bits = u32::from(f_code.saturating_sub(1));
    let mut size = (i32::from(code) - 1) << more_bits;
    if more_bits > 0 {
        size += bits.read(more_bits) as i32;
    }
    size += 1;
    let vector = if is_negative { old - size } else { old + size };
    // Vectors go around in a circle of 32 << more_bits.
    let unused = 32 - 5 - more_bits;
    Ok(vector << unused >> unused)
}

/// Reads how far a DC is from the one before, 7.2.1.
#[inline(always)]
fn read_dc_difference(bits: &mut Bits, is_chroma: bool) -> Parsed<i32> {
    bits.need(10 + 11);
    let window = bits.window();
    let size = if is_chroma {
        tables::DC_SIZE_CHROMA.find((window >> 54) as u32)
    } else {
        tables::DC_SIZE_LUMA.find((window >> 55) as u32)
    };
    let (size, length) = size.ok_or(Damaged)?;
    bits.skip(length);
    if size == 0 {
        return Ok(0);
    }
    let size = u32::from(size);
    let value = bits.read(size) as i32;
    // The lower half of the values stands for negative ones.
    Ok(if value >> (size - 1) != 0 { value } else { value + 1 - (1 << size) })
}

/// What a block of coefficients is for the transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Content {
    /// All samples of the result are the same.
    Flat,
    Of(Shape),
}

/// What turns the levels of a block into coefficients.
struct Levels<'a> {
    entries: &'a [Entry; 64],
    scale: i32,
}

impl Levels<'_> {
    /// Reads the levels of a block, 7.2.2, and scales them, 7.4. The DC of an
    /// intra block is in `out` already.
    fn read<const INTRA: bool, const MPEG1: bool>(
        &self,
        bits: &mut Bits,
        codes: &CoefficientCodes,
        out: &mut Coefficients,
    ) -> Parsed<Content> {
        // A copy that nothing else points to can stay in registers.
        let mut local = *bits;
        let result = self.read_from::<INTRA, MPEG1>(&mut local, codes, out);
        *bits = local;
        result
    }

    #[inline(always)]
    fn read_from<const INTRA: bool, const MPEG1: bool>(
        &self,
        bits: &mut Bits,
        codes: &CoefficientCodes,
        out: &mut Coefficients,
    ) -> Parsed<Content> {
        // One less than the place of the next coefficient.
        let mut last = 0;
        let mut is_odd = if INTRA { i32::from(out[0]) } else { 0 };
        // All places of coefficients, one over the other.
        let mut reach = 0;
        if !INTRA {
            bits.need(32);
            // At the start of a block a 1 can't be the end of it, so it is the
            // shortest code for a level of 1.
            if bits.window() >> 63 != 0 {
                let is_negative = bits.window() << 1 >> 63 != 0;
                bits.skip(2);
                let value = self.scaled::<MPEG1>(self.entries[0], if is_negative { -3 } else { 3 });
                is_odd = value;
                out[0] = value as i16;
            } else {
                last = u32::MAX;
            }
        }
        loop {
            bits.need(32);
            let step = codes.find(bits.window());
            let mut place = last.wrapping_add(step.advance());
            let mut doubled_level = step.doubled_level();
            if place < 64 {
                bits.skip(step.length());
            } else if step.advance() == Step::END_ADVANCE {
                bits.skip(step.length());
                break;
            } else if step.advance() == Step::ESCAPE_ADVANCE {
                let (run, level, rest) = read_escape::<MPEG1>(*bits);
                *bits = rest;
                place = last.wrapping_add(run + 1);
                if place >= 64 || level == 0 {
                    return Err(Damaged);
                }
                doubled_level = 2 * level + if INTRA { 0 } else { level.signum() };
            } else {
                return Err(Damaged);
            }
            let entry = self.entries[place as usize];
            let value = self.scaled::<MPEG1>(entry, doubled_level);
            is_odd ^= value;
            out[usize::from(entry.to & 63)] = value as i16;
            reach |= entry.to;
            last = place;
        }
        let content =
            if last == 0 { Content::Flat } else { Content::Of(Shape::reaching(reach)) };
        if MPEG1 {
            return Ok(content);
        }
        // Mismatch control, 7.4.4.
        if is_odd & 1 != 0 {
            return Ok(content);
        }
        out[63] ^= 1;
        // The last coefficient changes no sample by more than a quarter.
        let is_flat = content == Content::Flat && out[0] & 7 == 0;
        Ok(if is_flat { Content::Flat } else { Content::Of(Shape::reaching(reach)) })
    }

    /// The coefficient of a level, 7.4.2.3 and 7.4.3.
    #[inline(always)]
    fn scaled<const MPEG1: bool>(&self, entry: Entry, doubled_level: i32) -> i32 {
        let product = doubled_level * i32::from(entry.weight) * self.scale;
        // Divided by 32 and rounded towards zero: 31 more if it is negative. No
        // product has more than 27 bits.
        let mut value = (product + (product as u32 >> 27) as i32) >> 5;
        if MPEG1 && value & 1 == 0 {
            // Even values move towards zero by one, ISO/IEC 11172-2, 2.4.4.
            value -= value.signum();
        }
        value.clamp(-2048, 2047)
    }
}

/// A run and a level that have no code, 7.2.2.3, and the bits behind them.
/// MPEG-1 has its own way.
#[cold]
fn read_escape<const MPEG1: bool>(mut bits: Bits) -> (u32, i32, Bits) {
    bits.skip(6);
    let run = bits.read(6);
    let level = if MPEG1 {
        match bits.read(8) as i32 {
            0 => bits.read(8) as i32,
            128 => bits.read(8) as i32 - 256,
            level => i32::from(level as u8 as i8),
        }
    } else {
        (bits.read(12) as i32) << 20 >> 20
    };
    (run, level, bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits written as zeros and ones, packed into bytes.
    fn pack(text: &str) -> Vec<u8> {
        let digits: Vec<u8> = text.bytes().filter(|byte| *byte != b' ').collect();
        digits
            .chunks(8)
            .map(|byte| byte.iter().enumerate().fold(0, |sum, (i, bit)| sum | (bit - b'0') << (7 - i)))
            .collect()
    }

    /// Reads a block with a scale of 16 (8 in MPEG-1), and all weights 16.
    fn read<const INTRA: bool, const MPEG1: bool>(
        dc: i16,
        text: &str,
    ) -> Option<(Vec<(usize, i16)>, Content)> {
        let entries = tables::ZIGZAG.map(|to| Entry { to, weight: 16 });
        let levels = Levels { entries: &entries, scale: 16 };
        let codes = if INTRA { &tables::ZERO_INTRA } else { &tables::ZERO };
        let mut out = [0; 64];
        out[0] = dc;
        let data = pack(text);
        let shape = levels.read::<INTRA, MPEG1>(&mut Bits::new(&data), codes, &mut out);
        let set = out.iter().copied().enumerate().filter(|(_, value)| *value != 0).collect();
        Some((set, shape.ok()?))
    }

    #[test]
    fn the_sum_of_a_block_is_made_odd() {
        // Level 1 at the start, by its short code: (2 + 1) * 16 * 16 / 32.
        assert_eq!(read::<false, false>(0, "10 10"), Some((vec![(0, 24), (63, 1)], Content::Flat)));
        // A run of 1 and level -1: even again.
        assert_eq!(read::<false, false>(0, "0111 10"), Some((vec![(1, -24), (63, 1)], Content::Of(Shape::Small))));
        // Intra levels get no half more. An odd DC keeps the sum odd.
        assert_eq!(read::<true, false>(1001, "110 10"), Some((vec![(0, 1001), (1, 16)], Content::Of(Shape::Small))));
        // 1004 / 8 is in the middle between two values, which the last
        // coefficient then decides.
        assert_eq!(read::<true, false>(1004, "10"), Some((vec![(0, 1004), (63, 1)], Content::Of(Shape::Small))));
        assert_eq!(read::<true, false>(1008, "10"), Some((vec![(0, 1008), (63, 1)], Content::Flat)));
    }

    #[test]
    fn mpeg_1_makes_every_level_odd_instead() {
        assert_eq!(read::<false, true>(0, "10 10"), Some((vec![(0, 23)], Content::Flat)));
        assert_eq!(read::<false, true>(0, "0111 10"), Some((vec![(1, -23)], Content::Of(Shape::Small))));
        assert_eq!(read::<true, true>(1024, "110 10"), Some((vec![(0, 1024), (1, 15)], Content::Of(Shape::Small))));
    }

    #[test]
    fn levels_without_a_code_and_too_large_ones() {
        // Run 0 and level 2047 or -2047: too large for a coefficient.
        let high = read::<true, false>(1, "000001 000000 011111111111 10");
        assert_eq!(high, Some((vec![(0, 1), (1, 2047), (63, 1)], Content::Of(Shape::Small))));
        let low = read::<true, false>(1, "000001 000000 100000000001 10");
        assert_eq!(low, Some((vec![(0, 1), (1, -2048)], Content::Of(Shape::Small))));
        // In MPEG-1 eight bits, or eight more: 5, -5, 200 and -200.
        for (code, level) in [
            ("00000101", 5),
            ("11111011", -5),
            ("00000000 11001000", 200),
            ("10000000 00111000", -200),
        ] {
            let block = read::<true, true>(8, &format!("000001 000001 {code} 10"));
            let value: i16 = 16 * level;
            let value = (value - value.signum()).clamp(-2048, 2047);
            assert_eq!(block, Some((vec![(0, 8), (8, value)], Content::Of(Shape::Small))), "{code}");
        }
        // Level 0, and a run out of the block.
        assert_eq!(read::<true, false>(8, "000001 000000 000000000000 10"), None);
        assert_eq!(read::<true, false>(8, "000001 111111 000000000001 10"), None);
        // No end.
        assert_eq!(read::<true, false>(8, "110"), None);
    }

    #[test]
    fn vectors_go_around_at_the_end_of_their_range() {
        let vector = |old, f_code, text| {
            read_vector_part(&mut Bits::new(&pack(text)), old, f_code).ok()
        };
        assert_eq!(vector(5, 1, "1"), Some(5));
        assert_eq!(vector(5, 1, "010"), Some(6));
        assert_eq!(vector(5, 1, "011"), Some(4));
        assert_eq!(vector(15, 1, "010"), Some(-16));
        assert_eq!(vector(-16, 1, "011"), Some(15));
        // Code 2 and two more bits: 4 + 3 + 1.
        assert_eq!(vector(0, 3, "0010 11"), Some(8));
        assert_eq!(vector(60, 3, "0010 11"), Some(-60));
        assert_eq!(vector(0, 1, "00000000"), None);
    }

    #[test]
    fn differences_of_the_dc() {
        let read = |text, is_chroma| read_dc_difference(&mut Bits::new(&pack(text)), is_chroma).ok();
        assert_eq!(read("100", false), Some(0));
        assert_eq!(read("00 1", false), Some(1));
        assert_eq!(read("00 0", false), Some(-1));
        assert_eq!(read("101 011", false), Some(-4));
        assert_eq!(read("110 100", true), Some(4));
        assert_eq!(read("1111111111 00000000000", true), Some(-2047));
    }
}
