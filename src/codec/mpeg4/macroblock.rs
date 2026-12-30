//! What the stream says about each macroblock before its blocks: ISO/IEC
//! 14496-2, 6.2.7, 7.5.5, 7.5.8 and 7.6.2.

use super::header::{Layer, PictureHeader, PictureKind};
use super::motion::Vector;
use super::picture::{Mode, Motion};
use super::tables::{self, kind};
use super::texture::{read_dc_difference, Damaged, Parsed};
use super::warp::Warp;
use crate::codec::mpeg2::bits::Bits;

/// How a macroblock is coded.
#[derive(Debug, Clone, Copy, Default)]
pub struct Macroblock {
    pub is_intra: bool,
    /// Predicted from the whole picture moved, instead of with vectors.
    pub is_global: bool,
    /// Which blocks have levels, the first one in bit 5.
    pub pattern: u32,
    pub scale: i32,
    /// Whether the DC of its blocks has codes of its own.
    pub has_dc_codes: bool,
    /// How far the DCs are from their prediction, if they come before all the
    /// blocks.
    pub dc: [i16; 6],
    /// Whether the first row or column of levels is predicted.
    pub has_prediction: bool,
    /// Whether each luma block has the lines of one field.
    pub has_field_blocks: bool,
    /// How it is predicted from the picture before and from the one after it.
    pub motion: [Option<Motion>; 2],
}

/// What a macroblock in a B picture takes from the one at the same place in the
/// picture after it, 7.5.9.5 and 7.6.2.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Times {
    /// How long after the picture before it is.
    pub since: i32,
    /// How long the two pictures are apart.
    pub distance: i32,
    /// The same two in frames, for fields.
    pub frames: [i32; 2],
}

impl Times {
    /// The times of three pictures, and how long a frame lasts.
    pub fn new(before: i64, at: i64, after: i64, frame: i64) -> Self {
        let (mut since, mut distance) = (at - before, (after - before).max(1));
        // Vectors have up to 13 bits, so 18 are left for the time. Only the
        // ratio matters.
        let (mut a, mut b) = (since.abs(), distance);
        while a != 0 {
            (a, b) = (b % a, a);
        }
        (since, distance) = (since / b, distance / b);
        while distance.max(since.abs()) >= 1 << 18 {
            (since, distance) = (since / 2, distance / 2);
        }
        let frames = [at, after].map(|time| {
            let count = (time + frame / 2).div_euclid(frame) - (before + frame / 2).div_euclid(frame);
            count.clamp(-(1 << 16), 1 << 16) as i32
        });
        Self { since: since as i32, distance: distance.max(1) as i32, frames }
    }
}

/// Reads macroblocks one after the other.
#[derive(Clone)]
pub struct Reader<'a> {
    pub header: &'a PictureHeader,
    pub layer: &'a Layer,
    pub times: Times,
    /// How the picture before is moved, if macroblocks can choose that.
    pub warp: Option<Warp>,
    pub scale: i32,
    /// The number of the first macroblock of the packet.
    pub first: usize,
    /// What the vectors of a B picture are coded against: forward and backward,
    /// for each field.
    pub predictors: [[Vector; 2]; 2],
}

impl Reader<'_> {
    /// Reads a macroblock of any picture but a B picture up to its vectors, or
    /// all of it that comes before the blocks. `motion` has the vectors of the
    /// whole picture, and `place` is where in it this one is.
    #[inline(always)]
    pub fn read(
        &mut self,
        bits: &mut Bits,
        motion: &mut [Motion],
        place: (usize, usize),
        across: usize,
    ) -> Parsed<Macroblock> {
        let Some(kind_code) = self.read_type(bits)? else {
            return Ok(self.skipped(motion, place, across));
        };
        let mut new = self.begin(bits, kind_code);
        if new.is_intra {
            new.has_prediction = !self.layer.is_short && bits.flag();
        }
        self.read_pattern(bits, &mut new)?;
        self.read_scale(bits, &mut new, kind_code);
        self.read_vectors(bits, &mut new, kind_code, motion, place, across)?;
        Ok(new)
    }

    /// The first part of a macroblock in a partitioned packet, 6.2.5.3.
    pub fn read_first(
        &mut self,
        bits: &mut Bits,
        motion: &mut [Motion],
        place: (usize, usize),
        across: usize,
    ) -> Parsed<(Macroblock, u8)> {
        let Some(kind_code) = self.read_type(bits)? else {
            return Ok((self.skipped(motion, place, across), tables::STUFFING));
        };
        let mut new = self.begin(bits, kind_code);
        if self.header.kind == PictureKind::Intra {
            self.read_scale(bits, &mut new, kind_code);
            Self::read_dcs(bits, &mut new)?;
        }
        self.read_vectors(bits, &mut new, kind_code, motion, place, across)?;
        Ok((new, kind_code))
    }

    /// The second part.
    pub fn read_second(
        &mut self,
        bits: &mut Bits,
        new: &mut Macroblock,
        kind_code: u8,
    ) -> Parsed<()> {
        if kind_code == tables::STUFFING {
            return Ok(());
        }
        if new.is_intra {
            new.has_prediction = bits.flag();
        }
        self.read_pattern(bits, new)?;
        if self.header.kind != PictureKind::Intra {
            self.read_scale(bits, new, kind_code);
            if new.is_intra {
                Self::read_dcs(bits, new)?;
            }
        }
        Ok(())
    }

    /// `None` for a macroblock of which nothing is coded.
    #[inline(always)]
    fn read_type(&self, bits: &mut Bits) -> Parsed<Option<u8>> {
        loop {
            bits.need(10);
            let table = if self.header.kind == PictureKind::Intra {
                &tables::TYPE_I
            } else {
                if bits.flag() {
                    return Ok(None);
                }
                &tables::TYPE_P
            };
            let (kind_code, length) = table.find(bits.peek(9)).ok_or(Damaged)?;
            bits.skip(length);
            if kind_code != tables::STUFFING {
                return Ok(Some(kind_code));
            }
            if bits.is_overrun() {
                return Err(Damaged);
            }
        }
    }

    #[inline(always)]
    fn begin(&mut self, bits: &mut Bits, kind_code: u8) -> Macroblock {
        let kind = kind_code >> 2;
        let mut new = Macroblock {
            is_intra: kind >= kind::INTRA,
            pattern: u32::from(kind_code & 3),
            scale: self.scale,
            // By the scale before this macroblock changes it.
            has_dc_codes: self.scale < self.header.dc_threshold && !self.layer.is_short,
            ..Macroblock::default()
        };
        if self.warp.is_some() && kind < kind::INTER_FOUR {
            new.is_global = bits.flag();
        }
        new
    }

    #[inline(always)]
    fn read_pattern(&self, bits: &mut Bits, new: &mut Macroblock) -> Parsed<()> {
        let (luma, length) = tables::LUMA_PATTERN.find(bits.peek(6)).ok_or(Damaged)?;
        bits.skip(length);
        let luma = if new.is_intra { luma } else { luma ^ 15 };
        new.pattern |= u32::from(luma) << 2;
        Ok(())
    }

    #[inline(always)]
    fn read_scale(&mut self, bits: &mut Bits, new: &mut Macroblock, kind_code: u8) {
        if matches!(kind_code >> 2, kind::INTER_QUANT | kind::INTRA_QUANT) {
            let more = [-1, -2, 1, 2][bits.read(2) as usize];
            self.scale = (self.scale + more).clamp(1, 31);
            new.scale = self.scale;
        }
    }

    /// The DCs of all blocks in a row, as partitioned packets have them.
    fn read_dcs(bits: &mut Bits, new: &mut Macroblock) -> Parsed<()> {
        if new.has_dc_codes {
            for (block, dc) in new.dc.iter_mut().enumerate() {
                *dc = read_dc_difference(bits, block > 3)? as i16;
            }
        }
        Ok(())
    }

    fn skipped(
        &self,
        motion: &mut [Motion],
        place: (usize, usize),
        across: usize,
    ) -> Macroblock {
        let own = match &self.warp {
            Some(warp) => Motion::one(warp.vector((16 * place.0, 16 * place.1))),
            None => Motion::default(),
        };
        motion[place.1 * across + place.0] = own;
        Macroblock {
            is_global: self.warp.is_some(),
            scale: self.scale,
            motion: [Some(own), None],
            ..Macroblock::default()
        }
    }

    /// Reads the vectors of a macroblock, and before that how its fields are
    /// coded.
    #[inline(always)]
    fn read_vectors(
        &self,
        bits: &mut Bits,
        new: &mut Macroblock,
        kind_code: u8,
        motion: &mut [Motion],
        place: (usize, usize),
        across: usize,
    ) -> Parsed<()> {
        let is_four = kind_code >> 2 == kind::INTER_FOUR;
        let mut parities = None;
        if self.layer.is_interlaced && !self.layer.is_partitioned {
            new.has_field_blocks = (new.is_intra || new.pattern != 0) && bits.flag();
            if !new.is_intra && !is_four && !new.is_global && bits.flag() {
                parities = Some([bits.flag(), bits.flag()]);
            }
        }
        let number = place.1 * across + place.0;
        if new.is_intra || new.is_global {
            motion[number] = Motion::one([0; 2]);
            if let Some(warp) = self.warp.as_ref().filter(|_| new.is_global) {
                motion[number] = Motion::one(warp.vector((16 * place.0, 16 * place.1)));
                new.motion[0] = Some(motion[number]);
            }
            return Ok(());
        }
        let around = Around { motion, number, x: place.0, across, first: self.first };
        let f_code = self.header.f_code[0];
        let vectors = match parities {
            Some(parities) => {
                let near = around.predicted(0, &[[0; 2]; 4]);
                let near = [near[0], near[1] / 2];
                let top = read_vector(bits, near, f_code)?;
                Motion::of_fields([top, read_vector(bits, near, f_code)?], parities)
            }
            None if is_four => {
                let mut vectors = [[0; 2]; 4];
                for block in 0..4 {
                    let near = around.predicted(block, &vectors);
                    vectors[block] = read_vector(bits, near, f_code)?;
                }
                Motion { mode: Mode::Four, vectors, ..Motion::default() }
            }
            None => Motion::one(read_vector(bits, around.predicted(0, &[[0; 2]; 4]), f_code)?),
        };
        motion[number] = vectors;
        new.motion[0] = Some(vectors);
        Ok(())
    }

    /// Reads a macroblock of a B picture up to its blocks. `other` is the one at
    /// its place in the picture after it.
    #[inline(always)]
    pub fn read_bidirectional(&mut self, bits: &mut Bits, other: &Motion) -> Parsed<Macroblock> {
        let mut new = Macroblock { scale: self.scale, ..Macroblock::default() };
        if other.mode == Mode::Skipped {
            // Then this one is like the picture before as well.
            new.motion[0] = Some(Motion::one([0; 2]));
            return Ok(new);
        }
        bits.need(24);
        if bits.flag() {
            new.motion = self.moved_like(other, [0; 2]);
            return Ok(new);
        }
        let has_pattern = !bits.flag();
        let [forward, backward] = match bits.peek(4) {
            0b1000.. => {
                bits.skip(1);
                [false; 2]
            }
            0b0100.. => {
                bits.skip(2);
                [true; 2]
            }
            0b0010.. => {
                bits.skip(3);
                [false, true]
            }
            0b0001 => {
                bits.skip(4);
                [true, false]
            }
            _ => return Err(Damaged),
        };
        let is_direct = !forward && !backward;
        if has_pattern {
            new.pattern = bits.read(6);
        }
        if !is_direct && new.pattern != 0 && bits.flag() {
            self.scale = (self.scale + if bits.flag() { 2 } else { -2 }).clamp(1, 31);
            new.scale = self.scale;
        }
        let mut parities = [None; 2];
        if self.layer.is_interlaced {
            new.has_field_blocks = new.pattern != 0 && bits.flag();
            if !is_direct && bits.flag() {
                for (parities, is_there) in parities.iter_mut().zip([forward, backward]) {
                    *parities = Some([is_there && bits.flag(), is_there && bits.flag()]);
                }
            }
        }
        if is_direct {
            let more = read_vector(bits, [0; 2], 1)?;
            new.motion = self.moved_like(other, more);
            return Ok(new);
        }
        for (direction, is_there) in [forward, backward].into_iter().enumerate() {
            if !is_there {
                continue;
            }
            let f_code = self.header.f_code[direction];
            let near = &mut self.predictors[direction];
            new.motion[direction] = Some(match parities[direction] {
                Some(parities) => {
                    let mut fields = [[0; 2]; 2];
                    for (field, near) in fields.iter_mut().zip(near) {
                        *field = read_vector(bits, [near[0], near[1] / 2], f_code)?;
                        // Vectors of the whole picture have lines half as far
                        // apart.
                        *near = [field[0], field[1].wrapping_mul(2)];
                    }
                    Motion::of_fields(fields, parities)
                }
                None => {
                    *near = [read_vector(bits, near[0], f_code)?; 2];
                    Motion::one(near[0])
                }
            });
        }
        Ok(new)
    }

    fn moved_like(&self, other: &Motion, more: Vector) -> [Option<Motion>; 2] {
        Self::direct(self.header, self.layer, &self.times, other, more)
    }

    /// The vectors of a macroblock that moves like the one at its place in the
    /// next picture. `more` is what it moves in addition.
    pub fn direct(
        header: &PictureHeader,
        layer: &Layer,
        times: &Times,
        other: &Motion,
        more: Vector,
    ) -> [Option<Motion>; 2] {
        let split = |vector, since, distance| split(vector, more, since, distance);
        if let Mode::Fields(parities) = other.mode {
            // How much later or earlier each field is than its frame, table
            // 7-13.
            let sign = if header.top_field_first { -1 } else { 1 };
            let more = [i32::from(parities[0]) * sign, (i32::from(parities[1]) - 1) * sign];
            let [since, distance] = times.frames;
            let both = [0, 1].map(|i| {
                split(other.fields[i], 2 * since + more[i], (2 * distance + more[i]).max(1))
            });
            return [
                Some(Motion::of_fields([both[0][0], both[1][0]], parities)),
                Some(Motion::of_fields([both[0][1], both[1][1]], [false, true])),
            ];
        }
        let Times { since, distance, .. } = *times;
        if other.mode != Mode::Four && !layer.has_quarter_samples {
            // One vector for all of it gives the same samples and takes less
            // time. Quarter samples are filtered block by block.
            let both = split(other.vectors[0], since, distance.max(1));
            return both.map(|vector| Some(Motion::one(vector)));
        }
        let mut motions = [Motion { mode: Mode::Four, ..Motion::default() }; 2];
        for (block, &vector) in other.vectors.iter().enumerate() {
            let both = split(vector, since, distance.max(1));
            motions[0].vectors[block] = both[0];
            motions[1].vectors[block] = both[1];
        }
        motions.map(Some)
    }
}

/// What a movement between two pictures is for one between them: from the first
/// one to there, and from there back to it. That is `since` of the `distance`
/// after the first picture. `more` is a correction.
#[inline(always)]
pub fn split(vector: Vector, more: Vector, since: i32, distance: i32) -> [Vector; 2] {
    let mut both = [[0; 2]; 2];
    for part in 0..2 {
        let whole = i32::from(vector[part]);
        let forward = since.wrapping_mul(whole) / distance + i32::from(more[part]);
        let backward = if more[part] == 0 {
            (since - distance).wrapping_mul(whole) / distance
        } else {
            forward - whole
        };
        both[0][part] = forward as i16;
        both[1][part] = backward as i16;
    }
    both
}

/// The vectors around a macroblock, 7.5.5.
pub struct Around<'a> {
    pub motion: &'a [Motion],
    pub number: usize,
    pub x: usize,
    pub across: usize,
    /// Nothing before this one counts.
    pub first: usize,
}

impl Around<'_> {
    /// What the vector of a block is coded against: in the middle between those
    /// to the left, above, and above to the right.
    #[inline(always)]
    pub fn predicted(&self, block: usize, own: &[Vector; 4]) -> Vector {
        let other = |is_inside: bool, back: usize, block: usize| -> Option<Vector> {
            // `back` before this one, if that is in the packet.
            let is_there = is_inside && self.number >= self.first + back;
            is_there.then(|| self.motion[self.number - back].vectors[block])
        };
        let left = |block| other(self.x > 0, 1, block);
        let above = |block| other(true, self.across, block);
        let right = |block| other(self.x + 1 < self.across, self.across - 1, block);
        let near = match block {
            0 => [left(1), above(2), right(2)],
            1 => [Some(own[0]), above(3), right(2)],
            2 => [left(3), Some(own[0]), Some(own[1])],
            _ => [Some(own[2]), Some(own[0]), Some(own[1])],
        };
        match near {
            [Some(a), Some(b), Some(c)] => median(a, b, c),
            // One that is missing counts as zero. If two are, the third counts.
            [None, None, None] => [0; 2],
            [Some(one), None, None] | [None, Some(one), None] | [None, None, Some(one)] => one,
            [a, b, c] => {
                let [a, b, c] = [a, b, c].map(Option::unwrap_or_default);
                median(a, b, c)
            }
        }
    }
}

#[inline(always)]
fn median(a: Vector, b: Vector, c: Vector) -> Vector {
    std::array::from_fn(|i| a[i].min(b[i]).max(a[i].max(b[i]).min(c[i])))
}

/// Reads a vector that is coded against `near`, 7.5.5.
#[inline(always)]
pub fn read_vector(bits: &mut Bits, near: Vector, f_code: u32) -> Parsed<Vector> {
    let mut vector = [0; 2];
    for (out, near) in vector.iter_mut().zip(near) {
        bits.need(20);
        let (size, length) = tables::MOTION.find((bits.window() >> 52) as u32).ok_or(Damaged)?;
        bits.skip(length);
        let mut value = i32::from(near);
        if size > 0 {
            let is_negative = bits.flag();
            let more = f_code - 1;
            let mut size = (i32::from(size) - 1) << more;
            if more > 0 {
                size += bits.read(more) as i32;
            }
            value += if is_negative { -size - 1 } else { size + 1 };
        }
        // Whatever is too long begins again at the other end.
        let unused = 32 - 5 - f_code;
        *out = (value << unused >> unused) as i16;
    }
    Ok(vector)
}
