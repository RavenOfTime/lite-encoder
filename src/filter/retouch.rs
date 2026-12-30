//! Filters that look at what is around a pixel: `avgblur`, `smartblur`,
//! `deband`, `sobel`, `edgedetect` and `delogo`.

use super::blur::{limited, rounded};
use super::format::{Picture, PixelFormat};
use super::measure::part;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// The rows of a plane without what is behind them, as the start of changing
/// it.
fn copied(picture: &Picture, plane: usize) -> (Vec<u8>, usize, usize) {
    let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
    let mut samples = Vec::with_capacity(width * height);
    (0..height).for_each(|y| samples.extend_from_slice(&picture.row(plane, y)[..width]));
    (samples, width, height)
}

/// The rows of one plane of a picture for writing.
fn rows_mut(picture: &mut Picture, plane: usize) -> impl Iterator<Item = &mut [u8]> {
    let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
    let stride = picture.strides[plane];
    picture.planes[plane].chunks_mut(stride).take(height).map(move |row| &mut row[..width])
}

/// So many samples are made at once.
const MANY: usize = 32;

// ------------------------------------------------------------------ avgblur --

struct AddSub<'a> {
    sums: &'a mut [u32],
    comes: &'a [u8],
    goes: &'a [u8],
}

impl Kernel for AddSub<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for ((sum, comes), goes) in self.sums.iter_mut().zip(self.comes).zip(self.goes) {
            *sum = sum.wrapping_add(u32::from(*comes)).wrapping_sub(u32::from(*goes));
        }
    }
}

/// How large a square may be for floats of 32 bits.
const SMALL: u32 = 8192;

/// Divides the sums of `count` samples, given as sums from the start of the row
/// on. The rest of the division is lost.
struct Means<'a> {
    out: &'a mut [u8],
    /// The sums up to the end of each square, and those up to its start.
    ends: &'a [u32],
    starts: &'a [u32],
    count: u32,
}

impl Kernel for Means<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Means { out, ends, starts, count } = self;
        let pixels = out.iter_mut().zip(ends).zip(starts);
        // With a half added no sum is so near to a multiple of the count that
        // the last bit of the share matters. Half a value less then makes the
        // nearest number the one below.
        if count <= SMALL {
            let share = 1.0 / count as f32;
            for ((out, end), start) in pixels {
                let sum = end.wrapping_sub(*start) as i32 as f32;
                *out = rounded((sum + 0.5) * share - 0.5);
            }
        } else {
            let share = 1.0 / f64::from(count);
            for ((out, end), start) in pixels {
                let sum = f64::from(end.wrapping_sub(*start) as i32);
                *out = ((sum + 0.5) * share - 0.5 + (1u64 << 52) as f64).to_bits() as u8;
            }
        }
    }
}

/// The mean of the square that goes `across` to both sides and `down` up and
/// down. What is outside is as the edge, and the rest of the division is lost.
pub fn average_blur(picture: &mut Picture, planes: [bool; 4], across: usize, down: usize) -> Result<()> {
    picture.check()?;
    for (plane, _) in (0..picture.planes.len()).zip(planes).filter(|(_, is_wanted)| *is_wanted) {
        let (source, width, height) = copied(picture, plane);
        let row = |y: usize| &source[y.min(height - 1) * width..][..width];
        // For each column the sum of the rows around.
        let mut sums: Vec<u32> = row(0).iter().map(|own| u32::from(*own) * down as u32).collect();
        for y in 0..=down {
            sums.iter_mut().zip(row(y)).for_each(|(sum, own)| *sum += u32::from(*own));
        }
        let count = ((2 * across + 1) * (2 * down + 1)) as u32;
        let mut totals = vec![0u32; width + 2 * across + 1];
        for (y, out) in rows_mut(picture, plane).enumerate() {
            // They may go over the end of 32 bits: only differences count.
            let mut total = 0u32;
            let (before, rest) = totals.split_at_mut(across + 1);
            let (middle, after) = rest.split_at_mut(width);
            for own in &mut before[1..] {
                total = total.wrapping_add(sums[0]);
                *own = total;
            }
            for (own, sum) in middle.iter_mut().zip(&sums) {
                total = total.wrapping_add(*sum);
                *own = total;
            }
            for own in after {
                total = total.wrapping_add(sums[width - 1]);
                *own = total;
            }
            let ends = &totals[2 * across + 1..];
            avx2::run(Means { out, ends, starts: &totals, count });
            let (comes, goes) = (row(y + down + 1), row(y.saturating_sub(down)));
            avx2::run(AddSub { sums: &mut sums, comes, goes });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- smartblur --

/// How `smartblur` softens one kind of planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Softness {
    /// The standard deviation of the bell.
    pub radius: f64,
    /// 1 is all of it, and what is below 0 makes sharper.
    pub strength: f64,
    /// With more than 0 only small steps are made softer, with less only large
    /// ones.
    pub threshold: i32,
}

/// The sum of rows, each times its share.
struct Taps<'a, F> {
    out: &'a mut [f32],
    /// The row for each share, as long as `out`.
    row: F,
    shares: &'a [f32],
}

impl<'a, F: Fn(usize) -> &'a [f32]> Kernel for Taps<'_, F> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        // So many sums stay near, and the compiler still sees a long loop: it
        // makes slow code of a short one.
        const LONG: usize = 256;
        let Taps { out, row, shares } = self;
        for (block, out) in out.chunks_mut(LONG).enumerate() {
            let mut sums = [0.0f32; LONG];
            let sums = &mut sums[..out.len()];
            for (at, share) in shares.iter().enumerate() {
                let from = &row(at)[block * LONG..][..sums.len()];
                for (sum, from) in sums.iter_mut().zip(from) {
                    *sum += *from * share;
                }
            }
            out.copy_from_slice(sums);
        }
    }
}

struct Threshold<'a> {
    row: &'a mut [u8],
    soft: &'a [f32],
    most: i32,
}

impl Kernel for Threshold<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Threshold { row, soft, most } = self;
        for (block, row) in row.chunks_mut(MANY).enumerate() {
            let before: [u8; MANY] = part(row, 0);
            let soft: [f32; MANY] = part(soft, block * MANY);
            let mut made = [0; MANY];
            for x in 0..MANY {
                let (before, after) = (i32::from(before[x]), i32::from(rounded(limited(soft[x]))));
                let step = after - before;
                let size = step.abs();
                // Between once and twice the threshold it goes from one to the
                // other.
                let kept = if most >= 0 {
                    let far = if size > 2 * most { 0 } else { most };
                    if (most == 0) | (size <= most) { size } else { far }
                } else {
                    let far = if size > -2 * most { size } else { size + most };
                    if size <= -most { 0 } else { far }
                };
                made[x] = (before + if step < 0 { -kept } else { kept }) as u8;
            }
            row.copy_from_slice(&made[..row.len()]);
        }
    }
}

/// Make a picture softer or sharper, but not everywhere.
pub fn smart_blur(picture: &mut Picture, plane: usize, softness: &Softness) -> Result<()> {
    picture.check()?;
    let Softness { radius, strength, threshold } = *softness;
    let reach = (((radius * 3.0 + 0.5) as usize) | 1) / 2;
    let bell = |at: usize| (-((at * at) as f64) / (2.0 * radius * radius)).exp();
    let sum = bell(0) + 2.0 * (1..=reach).map(bell).sum::<f64>();
    let half: Vec<f32> = (0..=reach)
        .map(|at| (bell(at) / sum * strength + if at == 0 { 1.0 - strength } else { 0.0 }) as f32)
        .collect();
    let shares: Vec<f32> = (0..=2 * reach).map(|at| half[at.abs_diff(reach)]).collect();
    let (source, width, height) = copied(picture, plane);
    let mut wide = vec![0.0f32; width + 2 * reach];
    let mut across = vec![0.0f32; source.len()];
    for (row, out) in source.chunks(width).zip(across.chunks_mut(width)) {
        wide[..reach].fill(f32::from(row[0]));
        wide[reach..].iter_mut().zip(row).for_each(|(out, own)| *out = f32::from(*own));
        wide[reach + width..].fill(f32::from(row[width - 1]));
        avx2::run(Taps { out, row: |at: usize| &wide[at..][..width], shares: &shares });
    }
    let mut soft = vec![0.0f32; width];
    for (y, row) in rows_mut(picture, plane).enumerate() {
        let from = |at: usize| {
            let from = (y + at).saturating_sub(reach).min(height - 1);
            &across[from * width..][..width]
        };
        avx2::run(Taps { out: &mut soft, row: from, shares: &shares });
        avx2::run(Threshold { row, soft: &soft, most: threshold });
    }
    Ok(())
}

// ------------------------------------------------------------------- deband --

/// Takes steps out of areas that should have none, by mixing samples from
/// around a pixel that are nearly as it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Deband {
    /// How far samples may be from each other, for each plane.
    pub thresholds: [i32; 4],
    /// How far away the others are: at most, or exactly if it is below 0.
    pub range: i32,
    /// The direction in radians: at most, or exactly if it is below 0.
    pub direction: f32,
    /// Whether the mean of the four counts, and not each of them.
    pub blurs: bool,
    /// Whether a pixel is only changed when all planes agree.
    pub is_coupled: bool,
}

/// [`Deband`] for pictures of one size.
#[derive(Debug, Clone)]
pub struct Debander {
    settings: Deband,
    /// Where the others are, for every pixel.
    places: Vec<(i16, i16)>,
    /// How far the furthest of them is, across or down.
    reach: usize,
    width: usize,
}

impl Debander {
    pub fn new(settings: Deband, width: u32, height: u32) -> Self {
        let place = |x: u32, y: u32| {
            let sine = (x as f32 * 12.9898 + y as f32 * 78.233).sin() * 43758.547;
            let chance = sine - sine.floor();
            let direction = match settings.direction {
                turn if turn < 0.0 => -turn,
                turn => chance * turn,
            };
            let far = match settings.range {
                range if range < 0 => range.saturating_neg(),
                range => (chance * range as f32) as i32,
            };
            ((direction.cos() * far as f32) as i16, (direction.sin() * far as f32) as i16)
        };
        let places: Vec<(i16, i16)> =
            (0..height).flat_map(|y| (0..width).map(move |x| place(x, y))).collect();
        let far = |(x, y): &(i16, i16)| usize::from(x.unsigned_abs().max(y.unsigned_abs()));
        let reach = places.iter().map(far).max().unwrap_or(0);
        Debander { settings, places, reach, width: width as usize }
    }

    /// The part of a row, `own` samples into the plane, whose others are all
    /// inside of the plane.
    fn run_inside(&self, plane: usize, samples: &[u8], width: usize, own: usize, places: &[(i16, i16)], out: &mut [u8]) {
        let most = self.settings.thresholds[plane];
        let blurs = self.settings.blurs;
        for (x, (out, (right, low))) in out.iter_mut().zip(places).enumerate() {
            let at = own + x;
            // The two on one diagonal are as far away in both directions.
            let (right, low) = (*right as isize, *low as isize * width as isize);
            let of = |step: isize| i32::from(samples[at.wrapping_add_signed(step)]);
            let (a, b, c, d) = (of(low + right), of(right - low), of(-low - right), of(low - right));
            let own = i32::from(*out);
            let mean = (a + b + c + d) >> 2;
            let is_near = if blurs {
                (own - mean).abs() < most
            } else {
                let far = (own - a).abs().max((own - b).abs());
                far.max((own - c).abs()).max((own - d).abs()) < most
            };
            *out = if is_near { mean } else { own } as u8;
        }
    }

    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        picture.check()?;
        let planes: Vec<_> = (0..picture.planes.len()).map(|plane| copied(picture, plane)).collect();
        // What each sample becomes, or nothing.
        let work = |plane: usize, x: usize, y: usize| -> (u8, bool) {
            let (samples, width, height) = &planes[plane];
            let (right, low) = self.places[y * self.width + x];
            let at = |x: isize, y: isize| {
                let (x, y) = (x.clamp(0, *width as isize - 1), y.clamp(0, *height as isize - 1));
                i32::from(samples[y as usize * width + x as usize])
            };
            let (x, y) = (x as isize, y as isize);
            let (right, low) = (right as isize, low as isize);
            let all = [
                at(x + right, y + low),
                at(x + right, y - low),
                at(x - right, y - low),
                at(x - right, y + low),
            ];
            let own = at(x, y);
            let mean = all.iter().sum::<i32>() / 4;
            let most = self.settings.thresholds[plane];
            let is_near = match self.settings.blurs {
                true => (own - mean).abs() < most,
                false => all.iter().all(|other| (own - other).abs() < most),
            };
            (if is_near { mean as u8 } else { own as u8 }, is_near)
        };
        let is_even = planes.iter().all(|(_, width, height)| (*width, *height) == (planes[0].1, planes[0].2));
        for plane in 0..picture.planes.len() {
            let (samples, width, height) = &planes[plane];
            for (y, row) in rows_mut(picture, plane).enumerate() {
                let reach = self.reach;
                let is_simple = !(self.settings.is_coupled && is_even)
                    && y >= reach
                    && y + reach < *height
                    && 2 * reach < *width;
                let inside = if is_simple { reach..width - reach } else { 0..0 };
                if is_simple {
                    let places = &self.places[y * self.width..][inside.clone()];
                    let out = &mut row[inside.clone()];
                    self.run_inside(plane, samples, *width, y * width + reach, places, out);
                }
                for (x, out) in row.iter_mut().enumerate() {
                    if inside.contains(&x) {
                        continue;
                    }
                    let (made, _) = work(plane, x, y);
                    let is_wanted = !self.settings.is_coupled
                        || !is_even
                        || (0..planes.len()).all(|plane| work(plane, x, y).1);
                    if is_wanted {
                        *out = made;
                    }
                }
            }
        }
        Ok(())
    }
}

// -------------------------------------------------------------------- edges --

struct SobelRow<'a> {
    out: &'a mut [u8],
    /// The rows above, here and below, with one more sample at both ends.
    rows: [&'a [u8]; 3],
    scale: f32,
    delta: f32,
}

impl Kernel for SobelRow<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let SobelRow { out, rows: [above, here, below], scale, delta } = self;
        for (block, out) in out.chunks_mut(MANY).enumerate() {
            let [a0, a1, a2] = threes(above, block * MANY);
            let [b0, _, b2] = threes(here, block * MANY);
            let [c0, c1, c2] = threes(below, block * MANY);
            let mut made = [0; MANY];
            for x in 0..MANY {
                let (across, down) = slope([a0[x], a1[x], a2[x]], [b0[x], b2[x]], [c0[x], c1[x], c2[x]]);
                let (across, down) = (i32::from(across), i32::from(down));
                let size = ((across * across + down * down) as f32).sqrt() * scale + delta;
                made[x] = rounded(limited(size - 0.4999));
            }
            out.copy_from_slice(&made[..out.len()]);
        }
    }
}

/// The two masks of Sobel over the samples above, beside and below one.
#[inline(always)]
fn slope(above: [u8; 3], here: [u8; 2], below: [u8; 3]) -> (i16, i16) {
    let [a0, a1, a2] = [i16::from(above[0]), i16::from(above[1]), i16::from(above[2])];
    let [b0, b2] = [i16::from(here[0]), i16::from(here[1])];
    let [c0, c1, c2] = [i16::from(below[0]), i16::from(below[1]), i16::from(below[2])];
    (a2 + 2 * b2 + c2 - (a0 + 2 * b0 + c0), c0 + 2 * c1 + c2 - (a0 + 2 * a1 + a2))
}

/// The samples left of, at and right of many, in a row that has one more at
/// both ends.
#[inline(always)]
fn threes<T: Copy + Default>(row: &[T], start: usize) -> [[T; MANY]; 3] {
    [part(row, start), part(row, start + 1), part(row, start + 2)]
}

/// How much light changes at each sample, by the two masks of Sobel.
pub fn sobel(picture: &mut Picture, planes: [bool; 4], scale: f32, delta: f32) -> Result<()> {
    picture.check()?;
    for (plane, _) in (0..picture.planes.len()).zip(planes).filter(|(_, is_wanted)| *is_wanted) {
        let (source, width, height) = copied(picture, plane);
        // What is outside is what is as far inside.
        let mirrored = |y: isize, wide: &mut Vec<u8>| {
            let y = if y < 0 { -y } else { y } as usize;
            let y = if y >= height { (2 * (height - 1)).saturating_sub(y) } else { y };
            let row = &source[y.min(height - 1) * width..][..width];
            wide.clear();
            wide.push(row[1.min(width - 1)]);
            wide.extend_from_slice(row);
            wide.push(row[width.saturating_sub(2)]);
        };
        let mut rows = [vec![], vec![], vec![]];
        rows.iter_mut().zip(-1..).for_each(|(row, y)| mirrored(y, row));
        for (y, out) in rows_mut(picture, plane).enumerate() {
            avx2::run(SobelRow { out, rows: [&rows[0], &rows[1], &rows[2]], scale, delta });
            rows.rotate_left(1);
            mirrored(y as isize + 2, &mut rows[2]);
        }
    }
    Ok(())
}

/// The thin lines that J. Canny finds ("A Computational Approach to Edge
/// Detection", IEEE Transactions on Pattern Analysis and Machine Intelligence,
/// 1986), each as light as the step is large. `low` and `high` say what counts
/// next to a line and alone.
pub fn edges(plane: &[u8], width: usize, height: usize, low: u8, high: u8) -> Vec<u8> {
    let mut out = vec![0; width * height];
    if width < 5 || height < 5 {
        return out;
    }
    let soft = softened(plane, width, height);
    let mut steps = vec![0u16; width * height];
    let mut turns = vec![0u8; width * height];
    let inner = width - 2;
    for y in 1..height - 1 {
        let row = |y: usize| &soft[y * width..][..width];
        let at = y * width + 1;
        let (steps, turns) = (&mut steps[at..][..inner], &mut turns[at..][..inner]);
        avx2::run(Steps { steps, turns, rows: [row(y - 1), row(y), row(y + 1)] });
    }
    // Only the top of each ridge stays, and only what can be part of a line.
    let mut thin = vec![0u8; width * height];
    let least = u16::from(low.min(high));
    for y in 1..height - 1 {
        let row = |y: usize| &steps[y * width..][..width];
        let at = y * width + 1;
        let (out, turns) = (&mut thin[at..][..inner], &turns[at..][..inner]);
        avx2::run(Ridge { out, turns, rows: [row(y - 1), row(y), row(y + 1)], least });
    }
    for y in 1..height - 1 {
        let row = |y: usize| &thin[y * width..][..width];
        let out = &mut out[y * width + 1..][..inner];
        avx2::run(Joined { out, rows: [row(y - 1), row(y), row(y + 1)], low, high });
    }
    out
}

/// How far light changes at each sample, and which way: 0 is across, 1 down to
/// the right, 2 down and 3 down to the left.
struct Steps<'a> {
    steps: &'a mut [u16],
    turns: &'a mut [u8],
    rows: [&'a [u8]; 3],
}

impl Kernel for Steps<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Steps { steps, turns, rows: [above, here, below] } = self;
        let outs = steps.chunks_mut(MANY).zip(turns.chunks_mut(MANY));
        for (block, (steps, turns)) in outs.enumerate() {
            let [a0, a1, a2] = threes(above, block * MANY);
            let [b0, _, b2] = threes(here, block * MANY);
            let [c0, c1, c2] = threes(below, block * MANY);
            let (mut sizes, mut ways) = ([0u16; MANY], [0u8; MANY]);
            for x in 0..MANY {
                let (across, down) = slope([a0[x], a1[x], a2[x]], [b0[x], b2[x]], [c0[x], c1[x], c2[x]]);
                let (wide, high) = (across.unsigned_abs(), down.unsigned_abs());
                sizes[x] = wide + high;
                // The tangent of an eighth of a half turn is 27146/65536, and
                // that of three eighths 2 more. Neither gives a whole number
                // here, so that what is lost behind the point does not count.
                let near = ((u32::from(wide) * 27_146) >> 16) as u16;
                let slope = if (across ^ down) >= 0 { 1 } else { 3 };
                let turn = if high > 2 * wide + near { 2 } else { slope };
                ways[x] = if high <= near { 0u16 } else { turn } as u8;
            }
            steps.copy_from_slice(&sizes[..steps.len()]);
            turns.copy_from_slice(&ways[..turns.len()]);
        }
    }
}

/// Leaves what is larger than its two neighbours in the direction of change.
struct Ridge<'a> {
    out: &'a mut [u8],
    turns: &'a [u8],
    rows: [&'a [u16]; 3],
    /// What is not above this is left out.
    least: u16,
}

impl Kernel for Ridge<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Ridge { out, turns, rows: [above, here, below], least } = self;
        for (block, out) in out.chunks_mut(MANY).enumerate() {
            let turns: [u8; MANY] = part(turns, block * MANY);
            let [a0, a1, a2] = threes(above, block * MANY);
            let [b0, b1, b2] = threes(here, block * MANY);
            let [c0, c1, c2] = threes(below, block * MANY);
            let mut made = [0; MANY];
            for x in 0..MANY {
                let turn = u16::from(turns[x]);
                // The larger of the two beside it, for each direction.
                let across = b0[x].max(b2[x]);
                let right = a0[x].max(c2[x]);
                let down = a1[x].max(c1[x]);
                let left = a2[x].max(c0[x]);
                let straight = if turn == 0 { across } else { down };
                let slope = if turn == 1 { right } else { left };
                let other = if turn & 1 == 0 { straight } else { slope };
                let own = b1[x];
                let kept = if own > other.max(least) { own } else { 0 };
                made[x] = kept.min(255) as u8;
            }
            out.copy_from_slice(&made[..out.len()]);
        }
    }
}

/// Leaves what is light enough alone or beside one that is.
struct Joined<'a> {
    out: &'a mut [u8],
    rows: [&'a [u8]; 3],
    low: u8,
    high: u8,
}

impl Kernel for Joined<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Joined { out, rows: [above, here, below], low, high } = self;
        for (block, out) in out.chunks_mut(MANY).enumerate() {
            let [a0, a1, a2] = threes(above, block * MANY);
            let [b0, b1, b2] = threes(here, block * MANY);
            let [c0, c1, c2] = threes(below, block * MANY);
            let mut made = [0; MANY];
            for x in 0..MANY {
                let own = b1[x];
                let above = a0[x].max(a1[x]).max(a2[x]);
                let below = c0[x].max(c1[x]).max(c2[x]);
                let around = above.max(below).max(b0[x]).max(b2[x]);
                let is_line = (own > high) | ((own > low) & (around > high));
                made[x] = if is_line { own } else { 0 };
            }
            out.copy_from_slice(&made[..out.len()]);
        }
    }
}

/// A bell over 5x5 samples. Two rows at each edge stay as they are.
fn softened(plane: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = plane.to_vec();
    for y in 2..height - 2 {
        let rows = std::array::from_fn(|at| &plane[(y + at - 2) * width..][..width]);
        avx2::run(Bell { out: &mut out[y * width + 2..][..width - 4], rows });
    }
    out
}

struct Bell<'a> {
    out: &'a mut [u8],
    /// Each with two more samples at both ends.
    rows: [&'a [u8]; 5],
}

impl Kernel for Bell<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const WIDE: usize = MANY + 4;
        let Bell { out, rows: [a, b, c, d, e] } = self;
        for (block, out) in out.chunks_mut(MANY).enumerate() {
            let row = |row: &[u8]| -> [u8; WIDE] { part(row, block * MANY) };
            let (a, b, c, d, e) = (row(a), row(b), row(c), row(d), row(e));
            // The rows are the same from above and from below, and so are the
            // columns. All of it fits into 16 bits: the shares add up to 159.
            let (mut far, mut near, mut own) = ([0u16; WIDE], [0u16; WIDE], [0u16; WIDE]);
            for x in 0..WIDE {
                far[x] = u16::from(a[x]) + u16::from(e[x]);
                near[x] = u16::from(b[x]) + u16::from(d[x]);
                own[x] = u16::from(c[x]);
            }
            let mut made = [0; MANY];
            for x in 0..MANY {
                let of = |row: &[u16; WIDE]| (row[x] + row[x + 4], row[x + 1] + row[x + 3], row[x + 2]);
                let ((a2, a1, a0), (b2, b1, b0), (c2, c1, c0)) = (of(&far), of(&near), of(&own));
                let sum = 2 * a2 + 4 * a1 + 5 * a0 + 4 * b2 + 9 * b1 + 12 * b0 + 5 * c2 + 12 * c1 + 15 * c0;
                made[x] = (sum / 159) as u8;
            }
            out.copy_from_slice(&made[..out.len()]);
        }
    }
}

/// [`edges`] for one plane of a picture, `over` it or in its place.
pub fn draw_edges(picture: &mut Picture, plane: usize, (low, high): (u8, u8), over: bool) -> Result<()> {
    picture.check()?;
    let (source, width, height) = copied(picture, plane);
    let lines = edges(&source, width, height, low, high);
    for (row, lines) in rows_mut(picture, plane).zip(lines.chunks(width)) {
        for (own, line) in row.iter_mut().zip(lines) {
            *own = if over { ((u16::from(*own) + u16::from(*line)) >> 1) as u8 } else { *line };
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- delogo --

/// Paint a box over with what is around it. Each pixel is a mean of the edges,
/// which count the more the nearer they are.
pub fn remove_logo(picture: &mut Picture, area: (u32, u32, u32, u32), shows: bool) -> Result<()> {
    picture.check()?;
    let (left, top, width, height) = area;
    let is_inside = left >= 1
        && top >= 1
        && left.checked_add(width).is_some_and(|end| end < picture.width)
        && top.checked_add(height).is_some_and(|end| end < picture.height);
    if !is_inside || width == 0 || height == 0 {
        return Err(Error::Spec("the box is not inside of the picture, with a pixel around it".into()));
    }
    let is_halved = picture.format == PixelFormat::Yuv420p;
    for plane in 0..picture.planes.len() {
        let half = is_halved && plane > 0;
        let low = |own: u32| if half { own / 2 } else { own } as usize;
        let up = |own: u32| if half { own.div_ceil(2) } else { own } as usize;
        // The edges just outside of the box.
        let (x0, y0) = ((low(left)).max(1) - 1, (low(top)).max(1) - 1);
        let (wide, high) = picture.format.plane_size(plane, picture.width, picture.height);
        let (x1, y1) = (up(left + width).min(wide - 1), up(top + height).min(high - 1));
        let stride = picture.strides[plane];
        let samples = &mut picture.planes[plane];
        let row = |y: usize, samples: &[u8]| samples[y * stride + x0..=y * stride + x1].to_vec();
        let (above, below) = (row(y0, samples), row(y1, samples));
        let column = |x: usize, samples: &[u8]| -> Vec<u8> {
            (y0..=y1).map(|y| samples[y * stride + x]).collect()
        };
        let (first, last) = (column(x0, samples), column(x1, samples));
        // Three of an edge next to each other.
        let mean = |edge: &[u8], at: usize| {
            let three = [at.max(1) - 1, at, (at + 1).min(edge.len() - 1)];
            three.iter().map(|at| f32::from(edge[*at])).sum::<f32>() / 3.0
        };
        let means = |edge: &[u8]| (0..edge.len()).map(|at| mean(edge, at)).collect::<Vec<f32>>();
        let (above, below, first, last) = (means(&above), means(&below), means(&first), means(&last));
        for y in y0 + 1..y1 {
            let (up, down) = (1.0 / (y - y0) as f32, 1.0 / (y1 - y) as f32);
            for x in x0 + 1..x1 {
                let (near, far) = (1.0 / (x - x0) as f32, 1.0 / (x1 - x) as f32);
                let sum = first[y - y0] * near
                    + last[y - y0] * far
                    + above[x - x0] * up
                    + below[x - x0] * down;
                samples[y * stride + x] = (sum / (near + far + up + down) + 0.5) as u8;
            }
        }
        if shows {
            let is_edge = |x: usize, y: usize| x == x0 || x == x1 || y == y0 || y == y1;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if is_edge(x, y) {
                        samples[y * stride + x] = 0;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where ffmpeg's `edgedetect=low=0.1:high=0.3` draws along a step that lies
    /// at a slant. At this slant the way of change is just nearer to a diagonal
    /// than to a row or a column.
    #[test]
    fn slanted_edges_are_thin() {
        let drawn = |along: usize, down: usize| {
            let light = |at: usize| if at % 16 * along + at / 16 * down > 80 { 200 } else { 30 };
            let plane: Vec<u8> = (0..256).map(light).collect();
            let lines = edges(&plane, 16, 16, 26, 77);
            let text = |row: &[u8]| -> String {
                row.iter().map(|&own| if own > 0 { '#' } else { '.' }).collect()
            };
            lines.chunks(16).map(text).collect::<Vec<_>>()
        };
        let steep = [
            "................", "..........##....", "..........#.....", "..........#.....",
            ".........#......", "........##......", "........#.......", ".......##.......",
            ".......#........", "......##........", "......#.........", ".....#..........",
            ".....#..........", "....##..........", "..###...........", "................",
        ];
        assert_eq!(drawn(7, 4), steep);
        let flat = [
            "................", "................", "..............#.", "..............#.",
            ".............##.", "...........###..", ".........##.....", ".......###......",
            ".....###........", "....##..........", ".###............", ".#..............",
            "................", "................", "................", "................",
        ];
        assert_eq!(drawn(4, 7), flat);
    }
}
