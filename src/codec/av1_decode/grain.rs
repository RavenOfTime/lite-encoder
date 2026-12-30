//! Film grain synthesis (7.18.3): noise that the encoder took out of the
//! film and describes with a few numbers. It goes on the output only, never
//! on what later frames predict from.

use super::grain_tables::GAUSSIAN_SEQUENCE;
use super::header::{FilmGrain, GrainPoints};
use super::sample::{Depth, Sample};

/// `LumaGrain` is 82 samples wide and 73 high; the chroma arrays are as
/// large or smaller.
const GRAIN_WIDTH: usize = 82;
const GRAIN_HEIGHT: usize = 73;
type Template = [[i16; GRAIN_WIDTH]; GRAIN_HEIGHT];

/// Rows of a noise stripe, and how many of them no other stripe reaches.
const STRIPE_ROWS: usize = 34;
const STRIPE_STEP: usize = 32;

/// The picture that gets the grain.
pub struct Target<'a, S> {
    pub planes: &'a mut [Vec<S>; 3],
    pub strides: [usize; 3],
    pub plane_count: usize,
    pub width: usize,
    pub height: usize,
    pub sub_x: usize,
    pub sub_y: usize,
    pub depth: Depth<S>,
    /// `matrix_coefficients` is `MC_IDENTITY`.
    pub is_identity: bool,
}

/// `RandomRegister` (7.18.3.2).
struct Random(u16);

impl Random {
    /// `get_random_number()`.
    fn next(&mut self, bits: u32) -> usize {
        let r = self.0;
        let bit = (r ^ r >> 1 ^ r >> 3 ^ r >> 12) & 1;
        self.0 = r >> 1 | bit << 15;
        usize::from(self.0 >> (16 - bits))
    }
}

/// `Round2()` for a value that may be negative.
fn round2(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

/// `GrainMin` and `GrainMax` (7.18.3.1).
#[derive(Clone, Copy)]
struct Limits {
    min: i32,
    max: i32,
}

impl Limits {
    fn new(bit_depth: u8) -> Limits {
        let centre = 128 << (bit_depth - 8);
        Limits { min: -centre, max: (256 << (bit_depth - 8)) - 1 - centre }
    }

    fn clip(self, value: i32) -> i16 {
        value.clamp(self.min, self.max) as i16
    }

    /// Blends grain that is already there with new grain, where two blocks
    /// overlap.
    fn blend(self, old: i16, new: i16, (old_weight, new_weight): (i32, i32)) -> i16 {
        self.clip(round2(i32::from(old) * old_weight + i32::from(new) * new_weight, 5))
    }
}

/// The weights of the overlapping rows or columns: two of them, or one for a
/// subsampled direction.
fn overlap_weights(subsampled: usize) -> &'static [(i32, i32)] {
    if subsampled == 1 {
        &[(23, 22)]
    } else {
        &[(27, 17), (17, 27)]
    }
}

/// White noise of a plane, before the filter (7.18.3.3).
fn white_noise(seed: u16, shift: u32, (width, height): (usize, usize)) -> Box<Template> {
    let mut random = Random(seed);
    let mut out = Box::new([[0; GRAIN_WIDTH]; GRAIN_HEIGHT]);
    for row in &mut out[..height] {
        for sample in &mut row[..width] {
            *sample = round2(i32::from(GAUSSIAN_SEQUENCE[random.next(11)]), shift) as i16;
        }
    }
    out
}

/// The generate grain process (7.18.3.3). Planes without grain get none.
fn generate<S: Sample>(grain: &FilmGrain, target: &Target<S>) -> [Option<Box<Template>>; 3] {
    let bit_depth = target.depth.bits();
    let shift = 12 - u32::from(bit_depth) + grain.grain_scale_shift;
    let limits = Limits::new(bit_depth);
    let lag = grain.ar_coeff_lag;
    // The coefficients of the samples before the current one, row by row.
    let before = 2 * lag * (lag + 1);
    let has_luma = grain.y_points.count > 0;
    // Adds what the filter makes of the samples above and to the left.
    let filter = |out: &mut Template, x: usize, y: usize, coeffs: &[i8], start: i32| {
        let mut sum = start;
        for (i, &c) in coeffs[..before].iter().enumerate() {
            let (row, col) = (i / (2 * lag + 1), i % (2 * lag + 1));
            sum += i32::from(out[y + row - lag][x + col - lag]) * i32::from(c);
        }
        out[y][x] = limits.clip(i32::from(out[y][x]) + round2(sum, grain.ar_coeff_shift));
    };
    let luma = has_luma.then(|| {
        let mut luma = white_noise(grain.seed, shift, (GRAIN_WIDTH, GRAIN_HEIGHT));
        for y in 3..GRAIN_HEIGHT {
            for x in 3..GRAIN_WIDTH - 3 {
                filter(&mut luma, x, y, &grain.ar_coeffs_y, 0);
            }
        }
        luma
    });
    let (sx, sy) = (target.sub_x, target.sub_y);
    let size = (if sx == 1 { 44 } else { GRAIN_WIDTH }, if sy == 1 { 38 } else { GRAIN_HEIGHT });
    let chroma = |points: &GrainPoints, seed: u16, coeffs: &[i8; 25]| {
        if target.plane_count == 1 || (points.count == 0 && !grain.chroma_scaling_from_luma) {
            return None;
        }
        let mut out = white_noise(grain.seed ^ seed, shift, size);
        for y in 3..size.1 {
            for x in 3..size.0 - 3 {
                // The last coefficient is for the luma grain in this place.
                let mut from_luma = 0;
                if let Some(luma) = &luma {
                    let (luma_x, luma_y) = (((x - 3) << sx) + 3, ((y - 3) << sy) + 3);
                    let rows = luma[luma_y..=luma_y + sy].iter();
                    let near = rows.flat_map(|row| &row[luma_x..=luma_x + sx]);
                    let sum: i32 = near.map(|&g| i32::from(g)).sum();
                    from_luma = round2(sum, (sx + sy) as u32) * i32::from(coeffs[before]);
                }
                filter(&mut out, x, y, coeffs, from_luma);
            }
        }
        Some(out)
    };
    let cb = chroma(&grain.cb_points, 0xb524, &grain.ar_coeffs_cb);
    let cr = chroma(&grain.cr_points, 0x49d8, &grain.ar_coeffs_cr);
    [luma, cb, cr]
}

/// The scaling lookup initialization process (7.18.3.4): a line through the
/// points. Entry 256 repeats entry 255, so that `scale()` needs no check.
fn scaling_table(points: &[(u8, u8)]) -> [i32; 257] {
    let mut table = [0; 257];
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return table;
    };
    table[..usize::from(first.0)].fill(i32::from(first.1));
    for pair in points.windows(2) {
        let (from, to) = (usize::from(pair[0].0), usize::from(pair[1].0));
        let start = i32::from(pair[0].1);
        let delta_x = (to - from) as i32;
        let delta = (i32::from(pair[1].1) - start) * ((65536 + (delta_x >> 1)) / delta_x);
        for (x, entry) in table[from..to].iter_mut().enumerate() {
            *entry = start + ((x as i32 * delta + 32768) >> 16);
        }
    }
    table[usize::from(last.0)..].fill(i32::from(last.1));
    table
}

/// `scale_lut()` (7.18.3.5).
#[inline]
fn scale(table: &[i32; 257], index: u16, bit_depth: u8) -> i32 {
    let shift = u32::from(bit_depth - 8);
    let x = usize::from(index >> shift).min(255);
    let rem = i32::from(index) - ((x as i32) << shift);
    table[x] + round2((table[x + 1] - table[x]) * rem, shift)
}

/// Fills one plane of a noise stripe (7.18.3.5), rows of `stride`.
fn noise_stripe(
    out: &mut [i16],
    stride: usize,
    template: &Template,
    grain: &FilmGrain,
    number: usize,
    (sx, sy): (usize, usize),
    limits: Limits,
) {
    let mut seed = grain.seed;
    seed ^= ((number * 37 + 178) as u16 & 255) << 8;
    seed ^= (number * 173 + 105) as u16 & 255;
    let mut random = Random(seed);
    let block = STRIPE_ROWS >> sx;
    let step = STRIPE_STEP >> sx;
    let weights = overlap_weights(sx);
    let mut x = 0;
    // The stride has room for whole blocks, the last of which starts inside
    // the picture.
    while x + block <= stride {
        let number = random.next(8);
        let start = |offset: usize, sub: usize| if sub == 1 { 6 + offset } else { 9 + offset * 2 };
        let from = (start(number >> 4, sx), start(number & 15, sy));
        for (row, source) in out.chunks_exact_mut(stride).zip(&template[from.1..]) {
            let row = &mut row[x..][..block];
            let source = &source[from.0..][..block];
            let mut done = 0;
            if grain.overlap && x > 0 {
                for ((to, &new), &weight) in row.iter_mut().zip(source).zip(weights) {
                    *to = limits.blend(*to, new, weight);
                }
                done = weights.len();
            }
            row[done..].copy_from_slice(&source[done..]);
        }
        x += step;
    }
}

/// The largest and smallest sample that noise may lead to.
struct Range {
    min: i32,
    max: i32,
}

/// The film grain synthesis process (7.18.3).
pub fn add_grain<S: Sample>(target: Target<S>, grain: &FilmGrain) {
    let templates = generate(grain, &target);
    let bit_depth = target.depth.bits();
    let limits = Limits::new(bit_depth);
    let high = target.depth.above_8();
    let luma_table = scaling_table(grain.y_points.as_slice());
    let tables = [&grain.y_points, &grain.cb_points, &grain.cr_points].map(|points| {
        if grain.chroma_scaling_from_luma { luma_table } else { scaling_table(points.as_slice()) }
    });
    let (luma, chroma) = if grain.clip_to_restricted_range {
        let chroma = if target.is_identity { 235 } else { 240 };
        (
            Range { min: 16 << high, max: 235 << high },
            Range { min: 16 << high, max: chroma << high },
        )
    } else {
        let max = (256 << high) - 1;
        (Range { min: 0, max }, Range { min: 0, max })
    };
    let subsampling = |plane: usize| if plane == 0 { (0, 0) } else { (target.sub_x, target.sub_y) };
    // This stripe's noise and the last one's, with room for whole blocks.
    let widths: [usize; 3] = std::array::from_fn(|plane| {
        let (sx, _) = subsampling(plane);
        (target.width.div_ceil(STRIPE_STEP) * STRIPE_STEP + 2) >> sx
    });
    let mut stripes: [[Vec<i16>; 2]; 3] = std::array::from_fn(|plane| {
        let (_, sy) = subsampling(plane);
        let size = if templates[plane].is_some() { widths[plane] * (STRIPE_ROWS >> sy) } else { 0 };
        [vec![0; size], vec![0; size]]
    });
    let mut noise = vec![0i16; target.width];
    let [luma_plane, cb_plane, cr_plane] = target.planes;
    let chroma_planes = [cb_plane, cr_plane];
    for number in 0..target.height.div_ceil(STRIPE_STEP) {
        for (plane, template) in templates.iter().enumerate() {
            if let Some(template) = template {
                let stripes = &mut stripes[plane];
                stripes.swap(0, 1);
                noise_stripe(
                    &mut stripes[0],
                    widths[plane],
                    template,
                    grain,
                    number,
                    subsampling(plane),
                    limits,
                );
            }
        }
        // Chroma first: it depends on luma without noise.
        for plane in [1, 2, 0] {
            if templates[plane].is_none() {
                continue;
            }
            let (sx, sy) = subsampling(plane);
            let width = target.width.div_ceil(1 << sx);
            let height = target.height.div_ceil(1 << sy);
            let first = number * (STRIPE_STEP >> sy);
            let stride = target.strides[plane];
            for i in 0..(STRIPE_STEP >> sy).min(height - first) {
                let y = first + i;
                let [new, old] = &stripes[plane];
                let noise = &mut noise[..width];
                noise.copy_from_slice(&new[i * widths[plane]..][..width]);
                if let (true, true, Some(&weight)) =
                    (grain.overlap, number > 0, overlap_weights(sy).get(i))
                {
                    let old = &old[(i + (STRIPE_STEP >> sy)) * widths[plane]..][..width];
                    for (to, &old) in noise.iter_mut().zip(old) {
                        *to = limits.blend(old, *to, weight);
                    }
                }
                let table = &tables[plane];
                let add = |sample: &mut S, index: u16, noise: i16, range: &Range| {
                    let scaled = scale(table, index, bit_depth) * i32::from(noise);
                    let value = sample.to_i32() + round2(scaled, grain.scaling_shift);
                    *sample = S::from_u16(value.clamp(range.min, range.max) as u16);
                };
                if plane == 0 {
                    let row = &mut luma_plane[y * stride..][..width];
                    for (sample, &noise) in row.iter_mut().zip(noise.iter()) {
                        add(sample, sample.to_u16(), noise, &luma);
                    }
                    continue;
                }
                let above = &luma_plane[(y << sy) * target.strides[0]..][..target.width];
                let row = &mut chroma_planes[plane - 1][y * stride..][..width];
                let (mult, luma_mult, offset) = if plane == 1 { grain.cb } else { grain.cr };
                let max = (256 << high) - 1;
                for (x, (sample, &noise)) in row.iter_mut().zip(noise.iter()).enumerate() {
                    let average = if sx == 1 {
                        let next = above[(2 * x + 1).min(target.width - 1)];
                        (above[2 * x].to_u16() + next.to_u16() + 1) >> 1
                    } else {
                        above[x].to_u16()
                    };
                    let index = if grain.chroma_scaling_from_luma {
                        average
                    } else {
                        let combined = i32::from(average) * (luma_mult - 128)
                            + sample.to_i32() * (mult - 128);
                        ((combined >> 6) + ((offset - 256) << high)).clamp(0, max) as u16
                    };
                    add(sample, index, noise, &chroma);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_random_register_starts_with_these_values() {
        let mut random = Random(1);
        // The one leaves at the bottom and comes back at the top, then it
        // moves down until bit 12 feeds the top again.
        let values: [usize; 5] = std::array::from_fn(|_| random.next(8));
        assert_eq!(values, [0x80, 0x40, 0x20, 0x10, 0x88]);
        assert_eq!(random.0, 0x8800);
    }

    #[test]
    fn scaling_goes_in_lines_from_point_to_point() {
        let table = scaling_table(&[(16, 40), (32, 72), (200, 30)]);
        assert_eq!([0, 16, 17, 24, 31, 32].map(|i| table[i]), [40, 40, 42, 56, 70, 72]);
        // 42 less over 168 steps: a quarter each.
        assert_eq!([34, 36, 116, 200, 255, 256].map(|i| table[i]), [72, 71, 51, 30, 30, 30]);
        assert_eq!(scaling_table(&[]), [0; 257]);
        // At 10 bits there are three samples between two entries.
        assert_eq!([64, 65, 66, 67, 68].map(|s| scale(&table, s, 10)), [40, 41, 41, 42, 42]);
        assert_eq!(scale(&table, 1023, 10), 30);
    }
}
