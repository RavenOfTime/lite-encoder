//! What stands in for macroblocks that were lost or damaged.
//!
//! The standard leaves this open. Here such a macroblock moves like one of its
//! neighbours, or like what was around its place in the picture before. Which of
//! them is found by trying: a motion is good if it also predicts what lies next
//! to the gap. Where there is no picture before, the gap is filled from its
//! sides.

use super::{
    read_dc_difference, read_levels, size_in, tables, Bits, Damaged, HalfBlock, LevelCodes, Lines,
    Macroblock, Mode, Motion, Parsed, Picture, PictureKind, Reader, ShortCodes, Stored, Target, Way,
    REVERSIBLE_INTRA, REVERSIBLE_OTHER,
};

/// What does not move.
const STILL: Motion = Motion { mode: Mode::One, vectors: [[0; 2]; 4], fields: [[0; 2]; 2] };

impl Picture<'_> {
    /// Fills in the macroblocks that this row has not got.
    #[cold]
    pub(super) fn conceal(&mut self) {
        let (row, sides) = (self.row, self.sides);
        for x in 0..self.layout.across {
            let number = row * self.layout.across + x;
            if self.is_done[number] {
                continue;
            }
            self.missing += 1;
            if self.header.kind == PictureKind::Bidirectional {
                // Nothing is predicted from this picture, so it needs less care.
                let motion = match &sides[1] {
                    Some(after) => {
                        let other = &after.motion(row)[x];
                        Reader::direct(self.header, self.layer, &self.times, other, [0; 2])
                    }
                    None => [Some(STILL), None],
                };
                self.compensate(&Macroblock { motion, ..Macroblock::default() }, (x, row));
            } else if let Some(before) = &sides[0] {
                // The mean of two guesses is wrong by less than either of them.
                let [best, second] = self.likely(before, x);
                let way = self.way();
                self.canvas.compensate(before, (x, row), &best, way);
                self.canvas.compensate(before, (x, row), &second, Way { is_second: true, ..way });
                self.motion[number] = best;
            }
        }
    }

    /// The two motions that fit best for a macroblock of the current row.
    fn likely(&mut self, before: &Stored, x: usize) -> [Motion; 2] {
        let row = self.row;
        let across = self.layout.across;
        let columns = x.saturating_sub(1)..(x + 2).min(across);
        let mut candidates = Vec::with_capacity(16);
        candidates.push(before.motion(row)[x]);
        candidates.push(STILL);
        for other in row.saturating_sub(1)..(row + 2).min(self.layout.rows) {
            candidates.extend(&before.motion(other)[columns.clone()]);
        }
        let number = row * across + x;
        if row > 0 {
            candidates.extend(&self.motion[(row - 1) * across..][columns]);
        }
        if x > 0 {
            candidates.push(self.motion[number - 1]);
        }
        if x + 1 < across && self.is_done[number + 1] {
            candidates.push(self.motion[number + 1]);
        }
        let mut best = [(u32::MAX, STILL); 2];
        for (i, motion) in candidates.iter().enumerate() {
            if candidates[..i].iter().any(|other| other.vectors == motion.vectors) {
                continue;
            }
            let new = (self.mismatch(before, motion, x), *motion);
            if new.0 < best[0].0 {
                best = [new, best[0]];
            } else if new.0 < best[1].0 {
                best[1] = new;
            }
        }
        best.map(|(_, motion)| motion)
    }

    /// Goes through a packet without decoding it and returns the number at which its
    /// macroblocks end, or nothing if it is damaged.
    ///
    /// Where the damage is remains open: most wrong codes are codes too, so it can
    /// take many macroblocks until one shows up that cannot be. That is why nothing
    /// of such a packet is used.
    pub(super) fn end_of(
        &mut self,
        mut reader: Reader,
        mut bits: Bits,
        numbers: std::ops::Range<usize>,
    ) -> Parsed<usize> {
        let sides = self.sides;
        let across = self.layout.across;
        let is_b = self.header.kind == PictureKind::Bidirectional;
        let bits = &mut bits;
        let end = numbers.end;
        for number in numbers {
            let place = self.place(number);
            let other = match &sides[1] {
                Some(after) if is_b => Some(&after.motion(place.1)[place.0]),
                _ => None,
            };
            // The packet after this one can be lost. What fills the last byte could
            // be codes of a macroblock too, so this has to come first.
            let left = bits.left() as u32;
            let is_over = if self.layer.is_short {
                left < 8 && bits.peek(8) == 0
            } else {
                (1..9).contains(&left) && is_filler(bits.peek(left), left)
            };
            if is_over && other.is_none_or(|other| other.mode != Mode::Skipped) {
                return Ok(number);
            }
            let new = if let Some(other) = other {
                if place.0 == 0 {
                    reader.predictors = Default::default();
                }
                reader.read_bidirectional(bits, other)?
            } else {
                reader.read(bits, &mut self.motion, place, across)?
            };
            match (self.layer.is_short, new.is_intra) {
                (true, _) => skim(bits, &ShortCodes, &new, Dcs::Bytes)?,
                (_, true) => skim(bits, &tables::INTRA, &new, Dcs::Coded)?,
                _ => skim(bits, &tables::OTHER, &new, Dcs::Coded)?,
            }
            if bits.is_overrun() {
                return Err(Damaged);
            }
        }
        // Up to eight bits fill the last byte, and some encoders add one. The last
        // packet can have anything behind it.
        if end < self.is_done.len() && bits.left() > 16 { Err(Damaged) } else { Ok(end) }
    }

    /// The same for the levels of a packet with partitions.
    pub(super) fn has_broken_levels(&self, mut bits: Bits, all: &[(Macroblock, u8)]) -> bool {
        all.iter().any(|(new, _)| {
            let result = match (self.layer.has_reversible_codes, new.is_intra) {
                (true, true) => skim(&mut bits, &*REVERSIBLE_INTRA, new, Dcs::Elsewhere),
                (true, false) => skim(&mut bits, &*REVERSIBLE_OTHER, new, Dcs::Elsewhere),
                (_, true) => skim(&mut bits, &tables::INTRA, new, Dcs::Elsewhere),
                _ => skim(&mut bits, &tables::OTHER, new, Dcs::Elsewhere),
            };
            result.is_err() || bits.is_overrun()
        })
    }

    /// How badly the macroblocks around the one in column `x` are predicted if
    /// they move like this.
    fn mismatch(&mut self, before: &Stored, motion: &Motion, x: usize) -> u32 {
        let halve = if self.layer.has_quarter_samples { 2 } else { 1 };
        let mean = |part: usize| {
            motion.vectors.iter().map(|vector| i32::from(vector[part])).sum::<i32>() / 4 / halve
        };
        let vector = [mean(0), mean(1)];
        let row = self.row;
        let has_right = x + 1 < self.layout.across && self.is_done[row * self.layout.across + x + 1];
        let around = [
            (row > 0).then(|| (x, row - 1)),
            // Whatever is to the left is there by now.
            (x > 0).then(|| (x - 1, row)),
            has_right.then_some((x + 1, row)),
        ];
        let stride = self.layout.stride(0);
        let mut sum = 0;
        for (x, row) in around.into_iter().flatten() {
            let mut samples = [0; 256];
            let target = Target { samples: &mut samples, stride: 16, size: (16, 16) };
            let block =
                HalfBlock::new(Lines::all(before), 0, (16 * x, 16 * row), (16, 16), vector);
            block.predict(target, 0, Way::default(), &mut self.canvas.room);
            for (y, predicted) in samples.as_chunks::<16>().0.iter().enumerate() {
                let line = if row >= self.canvas.first_row {
                    let line = 16 * (row - self.canvas.first_row) + y;
                    &self.canvas.band.planes[0][line * stride..][..stride]
                } else {
                    self.target.line(0, 16 * row + y)
                };
                let line = &line[16 * x..][..16];
                sum += predicted.iter().zip(line).map(|(a, b)| u32::from(a.abs_diff(*b))).sum::<u32>();
            }
        }
        sum
    }

    /// Fills in all that is missing of a picture that has none before it, and
    /// that is all in one band. Each sample is a mean of the nearest that are
    /// there above, below and to both sides, of which nearer ones count more.
    #[cold]
    pub(super) fn conceal_from_sides(&mut self) {
        let (across, rows) = (self.layout.across, self.layout.rows);
        for number in 0..across * rows {
            if self.is_done[number] {
                continue;
            }
            self.missing += 1;
            let (x, row) = (number % across, number / across);
            let is_there = |x: usize, row: usize| self.is_done[row * across + x];
            let above = (0..row).rev().find(|&row| is_there(x, row));
            let below = (row + 1..rows).find(|&row| is_there(x, row));
            let left = (0..x).rev().find(|&x| is_there(x, row));
            let right = (x + 1..across).find(|&x| is_there(x, row));
            for plane in 0..3 {
                let size = size_in(plane);
                let stride = self.layout.stride(plane);
                let samples = &mut self.canvas.band.planes[plane];
                for y in size * row..size * (row + 1) {
                    for x in size * x..size * (x + 1) {
                        let ends = [
                            above.map(|row| (size * (row + 1) - 1, x)),
                            below.map(|row| (size * row, x)),
                            left.map(|x| (y, size * (x + 1) - 1)),
                            right.map(|x| (y, size * x)),
                        ];
                        let (mut sum, mut all) = (0, 0);
                        for (end_y, end_x) in ends.into_iter().flatten() {
                            let weight = (1 << 16) / (end_y.abs_diff(y) + end_x.abs_diff(x)) as u32;
                            sum += weight * u32::from(samples[end_y * stride + end_x]);
                            all += weight;
                        }
                        let mean = (sum + all / 2).checked_div(all);
                        samples[y * stride + x] = mean.map_or(128, |mean| mean as u8);
                    }
                }
            }
        }
    }
}

/// How the DCs of an intra macroblock are sent, unless they are among the levels.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dcs {
    /// With codes, before the levels.
    Coded,
    /// As bytes, in video with a short header.
    Bytes,
    /// In another partition.
    Elsewhere,
}

/// Whether these last bits of a packet only fill its last byte, 5.2.4: a zero and
/// then ones.
fn is_filler(bits: u32, count: u32) -> bool {
    bits == (1 << (count - 1)) - 1
}

/// Goes over the blocks of a macroblock.
fn skim(
    bits: &mut Bits,
    codes: &impl LevelCodes,
    new: &Macroblock,
    dcs: Dcs,
) -> Parsed<()> {
    let has_dc = new.is_intra && (new.has_dc_codes || dcs == Dcs::Bytes);
    for block in 0..6 {
        match dcs {
            Dcs::Coded if has_dc => {
                read_dc_difference(bits, block > 3)?;
            }
            Dcs::Bytes if has_dc && matches!(bits.read(8), 0 | 128) => return Err(Damaged),
            _ => {}
        }
        if new.pattern >> (5 - block) & 1 != 0 {
            read_levels(bits, codes, usize::from(has_dc), |_, _, _| {})?;
        }
    }
    Ok(())
}
