//! Coding a macroblock as sixteen predicted 4x4 blocks (Intra_4x4).

use super::decide::{Current, PictureCoder};
use super::intra::{Predictions4x4, DC_4X4, MODES_4X4};
use super::macroblock::{ModeCode, BLOCK_ORDER};
use super::motion::COST_SHIFT;
use super::planes::Plane;
use super::transform::Blocks;

impl PictureCoder<'_> {
    /// Codes the luma as sixteen predicted 4x4 blocks into the trial. Gives
    /// up and returns false once that costs more than the best so far.
    ///
    /// Each block is predicted from the ones before it, so they are written
    /// into the picture on the way.
    pub(super) fn code_4x4(&mut self, current: &Current) -> bool {
        let mut counts = current.counts;
        let mut modes = [DC_4X4; 16];
        let trial = &mut *self.trial;
        let luma = &mut trial.luma;
        luma.dc = None;
        (luma.pattern, luma.bits, luma.error) = (0, 0, 0);
        let mut spent = u64::from(trial.chroma.error) * 256 + self.lambda * u64::from(trial.chroma.bits);
        let mut group_bits = 0;
        for (i, b) in BLOCK_ORDER.into_iter().enumerate() {
            let (bx, by) = (b % 4, b / 4);
            let (x, y) = (current.x * 16 + bx * 4, current.y * 16 + by * 4);
            let predictions = predictions_4x4(&self.io.picture.luma, current, (bx, by), (x, y));
            let source: [u8; 16] =
                std::array::from_fn(|p| current.source.luma[(by * 4 + p / 4) * 16 + bx * 4 + p % 4]);

            let likely = current.around.likely_mode(&modes, bx, by);
            let mut differences = [[0; 16]; 16];
            let mut costs = mode_costs(&source, &predictions.samples, &mut differences);
            let mode_bits = |mode: usize| if mode == usize::from(likely) { 1 } else { 4 };
            for (mode, cost) in costs.iter_mut().enumerate() {
                *cost = (*cost << COST_SHIFT) + mode_bits(mode) * self.price;
                if predictions.allowed >> mode & 1 == 0 {
                    *cost = u32::MAX;
                }
            }
            // The most promising modes, best first.
            let mut tried = [0usize; 8];
            let mut ways = 0;
            while ways < self.tools.modes_tried {
                let (mode, &cost) =
                    costs.iter().enumerate().min_by_key(|&(_, cost)| cost).expect("nine modes");
                if cost == u32::MAX {
                    break;
                }
                tried[ways] = mode;
                costs[mode] = u32::MAX;
                ways += 1;
            }
            let mut before = [[0i16; 8]; 16];
            for (row, differences) in before.iter_mut().zip(&differences) {
                for (value, &mode) in row.iter_mut().zip(&tried).take(ways) {
                    *value = differences[mode];
                }
            }
            let mut c = before;
            let coded = self.io.residual.intra_4x4(&mut c, ways, counts.luma_table(b));
            let errors = rebuild(&source, &before, &mut c);
            let mut chosen: Option<(u64, usize)> = None;
            for way in 0..ways {
                if coded[way].legal {
                    let bits = coded[way].bits + mode_bits(tried[way]);
                    let cost = u64::from(errors[way]) * 256 + self.lambda * u64::from(bits);
                    if chosen.is_none_or(|best| cost < best.0) {
                        chosen = Some((cost, way));
                    }
                }
            }
            let Some((cost, way)) = chosen else {
                return false;
            };
            spent += cost;
            if spent >= self.best.cost {
                return false;
            }

            let samples: [u8; 16] = std::array::from_fn(|p| c[p][way] as u8);
            let mode = tried[way] as u8;
            modes[b] = mode;
            trial.header.mode_codes[i] = ModeCode::new(mode, likely);
            luma.levels[b] = coded[way].levels;
            let total = coded[way].count;
            luma.counts[b] = total;
            counts.set_luma(b, total);
            luma.error += errors[way];
            group_bits += coded[way].bits;
            if total != 0 {
                luma.pattern |= 1 << (i / 4);
            }
            if i % 4 == 3 {
                // Four empty blocks are not written at all.
                if luma.pattern >> (i / 4) & 1 == 1 {
                    luma.bits += group_bits;
                }
                group_bits = 0;
            }
            for (r, row) in samples.as_chunks::<4>().0.iter().enumerate() {
                luma.samples[(by * 4 + r) * 16 + bx * 4..][..4].copy_from_slice(row);
            }
            self.io.picture.luma.write::<4>(x, y, &samples);
        }
        trial.modes = modes;
        true
    }
}

/// All predictions for the 4x4 block at (`bx`, `by`) of the macroblock, which
/// is at (`x`, `y`) in the picture.
fn predictions_4x4(
    plane: &Plane,
    current: &Current,
    (bx, by): (usize, usize),
    (x, y): (usize, usize),
) -> Predictions4x4 {
    /// Which blocks inside the macroblock, by raster position, find the one
    /// to their upper right already coded.
    const RIGHT_IS_CODED: u16 = 0b0101_0111_0101_0000;
    let at = plane.offset(x as i32, y as i32);
    let top = (y > 0).then(|| {
        let mut top: [u8; 8] = *plane.samples[at - plane.stride..].first_chunk().expect("a row above");
        let available = match (bx, by) {
            (3, 0) => current.around.above_right.is_some(),
            (_, 0) => true,
            _ => RIGHT_IS_CODED >> (by * 4 + bx) & 1 == 1,
        };
        if !available {
            // Spec 8.3.1.2: the last sample above stands in for them.
            let last = top[3];
            top[4..].fill(last);
        }
        top
    });
    let left = (x > 0).then(|| std::array::from_fn(|r| plane.samples[at + r * plane.stride - 1]));
    Predictions4x4::new(top, left, plane.samples[at - plane.stride - 1])
}

/// Makes samples of what `c` adds to the predictions of one 4x4 block, which
/// are given as their differences to the source. Returns the squared error of
/// each.
#[inline(never)]
fn rebuild(source: &[u8; 16], differences: &Blocks<8>, c: &mut Blocks<8>) -> [u32; 8] {
    let mut errors = [0i32; 8];
    for ((c, differences), &source) in c.iter_mut().zip(differences).zip(source) {
        let source = i16::from(source);
        for way in 0..8 {
            let sample = (source - differences[way]).saturating_add(c[way]).clamp(0, 255);
            c[way] = sample;
            let error = sample - source;
            errors[way] += i32::from(error) * i32::from(error);
        }
    }
    errors.map(|error| error as u32)
}

/// Transformed differences between a 4x4 block and each of its predictions.
/// The differences themselves are left in `d`.
#[inline(never)]
fn mode_costs(source: &[u8; 16], predictions: &[[u8; 16]; 16], d: &mut Blocks<16>) -> [u32; MODES_4X4] {
    // As in the coefficient layout, all modes go side by side.
    for ((d, &source), predictions) in d.iter_mut().zip(source).zip(predictions) {
        for mode in 0..16 {
            d[mode] = i16::from(source) - i16::from(predictions[mode]);
        }
    }
    let mut t = [[0i16; 16]; 16];
    for (d, t) in d.as_chunks::<4>().0.iter().zip(t.as_chunks_mut::<4>().0) {
        for mode in 0..16 {
            let (s0, s1) = (d[0][mode] + d[1][mode], d[0][mode] - d[1][mode]);
            let (s2, s3) = (d[2][mode] + d[3][mode], d[2][mode] - d[3][mode]);
            t[0][mode] = s0 + s2;
            t[1][mode] = s0 - s2;
            t[2][mode] = s1 + s3;
            t[3][mode] = s1 - s3;
        }
    }
    // The last butterfly and the halving are left out as in `satd`.
    let mut sums = [0i16; 16];
    for x in 0..4 {
        let (a, b, c, d) = (&t[x], &t[4 + x], &t[8 + x], &t[12 + x]);
        for mode in 0..16 {
            let (s0, s1) = (a[mode] + b[mode], a[mode] - b[mode]);
            let (s2, s3) = (c[mode] + d[mode], c[mode] - d[mode]);
            sums[mode] += s0.abs().max(s2.abs()) + s1.abs().max(s3.abs());
        }
    }
    std::array::from_fn(|mode| sums[mode] as u32)
}

