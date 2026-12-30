//! Pictures between two others, for `minterpolate`: each block of the new
//! picture lies on a straight way from the first picture to the second, and the
//! way is the one along which both look the same.

use super::blend::alike;
use super::format::{Picture, PixelFormat};
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// Blocks are this wide, and mixed with their neighbours over twice as much.
const BLOCK: usize = 8;
const WINDOW: usize = 2 * BLOCK;
/// How far pixels are searched, on both sides together.
const MOST: i32 = 64;
/// What a step away from the ways around costs, for a block of 16x16.
const LAMBDA: u32 = 12;

/// Luma with room around it, so that no way leads out of it.
struct Level {
    samples: Vec<u8>,
    stride: usize,
    width: usize,
    height: usize,
    edge: usize,
}

impl Level {
    fn new(rows: impl Iterator<Item = Vec<u8>>, width: usize, height: usize, edge: usize) -> Self {
        let stride = width + 2 * edge;
        let mut samples = Vec::with_capacity(stride * (height + 2 * edge));
        for (y, row) in rows.enumerate() {
            let start = samples.len();
            samples.resize(start + edge, row[0]);
            samples.extend_from_slice(&row);
            samples.resize(start + stride, row[width - 1]);
            if y == 0 {
                for _ in 0..edge {
                    samples.extend_from_within(start..start + stride);
                }
            }
        }
        let last = samples.len() - stride;
        for _ in 0..edge {
            samples.extend_from_within(last..last + stride);
        }
        Level { samples, stride, width, height, edge }
    }

    fn of(picture: &Picture, plane: usize, edge: usize) -> Self {
        let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
        let rows = (0..height).map(|y| picture.row(plane, y)[..width].to_vec());
        Level::new(rows, width, height, edge)
    }

    /// Half as large.
    fn halved(&self, edge: usize) -> Self {
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let row = |y: usize| {
            let (above, below) = (self.at(0, 2 * y as i32), self.at(0, 2 * y as i32 + 1));
            let two = |start: usize, x: usize| {
                u32::from(self.samples[start + 2 * x]) + u32::from(self.samples[start + 2 * x + 1])
            };
            (0..width).map(|x| ((two(above, x) + two(below, x) + 2) >> 2) as u8).collect()
        };
        Level::new((0..height).map(row), width, height, edge)
    }

    /// Where the sample at a place is, which has to be inside of the edges.
    fn at(&self, x: i32, y: i32) -> usize {
        let (edge, most) = (self.edge as i32, |size: usize| (size + self.edge) as i32);
        let x = x.clamp(-edge, most(self.width) - 1) + edge;
        let y = y.clamp(-edge, most(self.height) - 1) + edge;
        y as usize * self.stride + x as usize
    }

    /// The start of a block that is all inside of the edges.
    fn block(&self, x: i32, y: i32, size: usize) -> usize {
        let (edge, size) = (self.edge as i32, size as i32);
        let x = x.clamp(-edge, self.width as i32 + edge - size) + edge;
        let y = y.clamp(-edge, self.height as i32 + edge - size) + edge;
        y as usize * self.stride + x as usize
    }
}

struct Sad<'a, const SIZE: usize> {
    one: &'a [u8],
    other: &'a [u8],
    strides: (usize, usize),
}

impl<const SIZE: usize> Kernel for Sad<'_, SIZE> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        for y in 0..SIZE {
            let one: &[u8; SIZE] = self.one[y * self.strides.0..][..SIZE].try_into().expect("a row");
            let other: &[u8; SIZE] = self.other[y * self.strides.1..][..SIZE].try_into().expect("a row");
            let row = one.iter().zip(other).map(|(a, b)| u32::from(a.abs_diff(*b)));
            sum += row.sum::<u32>();
        }
        sum
    }
}

/// A way in pixels from the first picture to the second.
type Way = (i32, i32);

/// The ways of all blocks of a picture.
struct Ways {
    across: usize,
    down: usize,
    all: Vec<Way>,
}

impl Ways {
    fn get(&self, x: i32, y: i32) -> Way {
        let x = x.clamp(0, self.across as i32 - 1) as usize;
        let y = y.clamp(0, self.down as i32 - 1) as usize;
        self.all[y * self.across + x]
    }
}

/// Search on one level. `before` are the ways of a coarser one, whose blocks are
/// `ratio` times as large in these pixels.
fn search<const SIZE: usize>(
    first: &Level,
    second: &Level,
    before: Option<(&Ways, i32, i32)>,
    step: usize,
    reach: i32,
) -> Ways {
    let (across, down) = (first.width.div_ceil(step), first.height.div_ceil(step));
    let mut ways = Ways { across, down, all: vec![(0, 0); across * down] };
    let weight = LAMBDA * (SIZE * SIZE) as u32 / 256;
    let inset = (SIZE as i32 - step as i32) / 2;
    for y in 0..down {
        for x in 0..across {
            let (left, top) = ((x * step) as i32 - inset, (y * step) as i32 - inset);
            // Half of the way lies before the new picture, and half behind it.
            let cost = |(dx, dy): Way| {
                let one = first.block(left - (dx >> 1), top - (dy >> 1), SIZE);
                let other = second.block(left + dx - (dx >> 1), top + dy - (dy >> 1), SIZE);
                avx2::run(Sad::<SIZE> {
                    one: &first.samples[one..],
                    other: &second.samples[other..],
                    strides: (first.stride, second.stride),
                })
            };
            // What is known around: this row to the left, the one above, and
            // the coarser level.
            let mut near = [(0, 0); 8];
            let mut count = 1;
            let mut add = |way: Way| {
                near[count] = way;
                count += 1;
            };
            if x > 0 {
                add(ways.all[y * across + x - 1]);
            }
            if y > 0 {
                add(ways.all[(y - 1) * across + x]);
                add(ways.get(x as i32 + 1, y as i32 - 1));
            }
            let mut like = (0, 0);
            if let Some((coarse, ratio, scale)) = before {
                let (cx, cy) = (x as i32 / ratio, y as i32 / ratio);
                let grown = |(dx, dy): Way| (dx * scale, dy * scale);
                like = grown(coarse.get(cx, cy));
                add(like);
                let side = |own: usize| if own as i32 % ratio * 2 >= ratio { 1 } else { -1 };
                add(grown(coarse.get(cx + side(x), cy)));
                add(grown(coarse.get(cx, cy + side(y))));
            } else if x > 0 {
                like = ways.all[y * across + x - 1];
            }
            let price = |(dx, dy): Way| {
                let far = (dx - like.0).unsigned_abs() + (dy - like.1).unsigned_abs();
                far.min(16) * weight
            };
            let mut best = (u32::MAX, (0, 0));
            let try_one = |way: Way, best: &mut (u32, Way)| {
                if way.0.abs() > MOST || way.1.abs() > MOST {
                    return false;
                }
                let cost = cost(way) + price(way);
                let is_better = cost < best.0;
                if is_better {
                    *best = (cost, way);
                }
                is_better
            };
            for way in &near[..count] {
                try_one(*way, &mut best);
            }
            if before.is_none() {
                for dy in -reach..=reach {
                    for dx in -reach..=reach {
                        try_one((dx, dy), &mut best);
                    }
                }
            } else {
                // Down the hill in single steps.
                for _ in 0..reach {
                    let (_, (dx, dy)) = best;
                    let mut is_better = false;
                    for (right, low) in
                        [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
                    {
                        is_better |= try_one((dx + right, dy + low), &mut best);
                    }
                    if !is_better {
                        break;
                    }
                }
            }
            ways.all[y * across + x] = best.1;
        }
    }
    ways
}

/// The middle one of nine ways, which takes out those that are unlike all
/// around.
fn smoothed(ways: &Ways) -> Ways {
    let mut all = Vec::with_capacity(ways.all.len());
    for y in 0..ways.down as i32 {
        for x in 0..ways.across as i32 {
            let near: [Way; 9] = std::array::from_fn(|at| {
                let at = at as i32;
                ways.get(x + at % 3 - 1, y + at / 3 - 1)
            });
            // The one that is nearest to all others.
            let far = |way: &Way| {
                let steps = near.iter().map(|own| (own.0 - way.0).abs() + (own.1 - way.1).abs());
                steps.sum::<i32>()
            };
            let own = ways.get(x, y);
            let best = near.iter().copied().min_by_key(far).unwrap_or(own);
            // A way that only a few pixels part from the others stays.
            all.push(if far(&own) - far(&best) > 27 { best } else { own });
        }
    }
    Ways { all, ..*ways }
}

/// Two pictures, and what moves from one to the other.
pub struct Motion {
    /// For each plane both pictures, and what one of their pixels is in luma.
    planes: Vec<([Level; 2], i32)>,
    format: PixelFormat,
    size: (u32, u32),
    ways: Ways,
    /// How much each sample of a window counts. Four of them are 1024.
    window: [u16; WINDOW * WINDOW],
}

impl Motion {
    pub fn new(first: &Picture, second: &Picture) -> Result<Self> {
        alike(first, second)?;
        if first.format != PixelFormat::Yuv420p {
            return Err(Error::Spec("motion is searched in yuv420p".into()));
        }
        const EDGE: usize = MOST as usize + WINDOW;
        let planes: Vec<_> = (0..3)
            .map(|plane| {
                let part = if plane == 0 { 1 } else { 2 };
                let level = |picture| Level::of(picture, plane, EDGE / part + 4);
                ([level(first), level(second)], part as i32)
            })
            .collect();
        let [one, other] = &planes[0].0;
        let half = [one.halved(EDGE), other.halved(EDGE)];
        let quarter = [half[0].halved(EDGE), half[1].halved(EDGE)];
        let coarse = search::<8>(&quarter[0], &quarter[1], None, 4, MOST / 8);
        let coarse = smoothed(&coarse);
        // Blocks of 16 pixels, and then of 8.
        let middle = search::<16>(&half[0], &half[1], Some((&coarse, 1, 2)), 8, 4);
        let fine = search::<16>(one, other, Some((&middle, 1, 2)), 16, 4);
        let fine = search::<16>(one, other, Some((&fine, 2, 1)), BLOCK, 3);
        let ways = smoothed(&fine);
        let rise: [u32; WINDOW] = std::array::from_fn(|at| {
            let at = if at < BLOCK { at } else { WINDOW - 1 - at } as u32;
            2 * at + 1
        });
        // Each line of a window and that of its neighbour are 16 together.
        let window = std::array::from_fn(|at| (rise[at / WINDOW] * rise[at % WINDOW] * 4) as u16);
        let size = (first.width, first.height);
        Ok(Motion { planes, format: first.format, size, ways, window })
    }

    /// The picture at a time between both, from 0 to 1.
    pub fn at(&self, time: f32) -> Result<Picture> {
        let mut made = Picture::new(self.format, self.size.0, self.size.1)?;
        for (plane, (levels, part)) in self.planes.iter().enumerate() {
            let stride = made.strides[plane];
            self.plane(levels, *part, time, &mut made.planes[plane], stride);
        }
        Ok(made)
    }

    fn plane(&self, levels: &[Level; 2], part: i32, time: f32, out: &mut [u8], stride: usize) {
        let [first, second] = levels;
        let (width, height) = (first.width, first.height);
        let block = BLOCK / part as usize;
        let size = 2 * block;
        let mut sums = vec![0u32; (width + 2 * size) * (height + 2 * size)];
        let wide = width + 2 * size;
        let share = (time * 256.0).round() as u32;
        // In 1/16 of a sample.
        let place = |way: i32, time: f32| (way as f32 * time * 16.0 / part as f32).round() as i32;
        // One block more on each side, for the windows reach over the edge.
        for y in -1..=self.ways.down as i32 {
            for x in -1..=self.ways.across as i32 {
                let (dx, dy) = self.ways.get(x, y);
                let (left, top) =
                    (x * block as i32 - block as i32 / 2, y * block as i32 - block as i32 / 2);
                if left >= width as i32 || top >= height as i32 {
                    continue;
                }
                let at = (top + size as i32) as usize * wide + (left + size as i32) as usize;
                let one = Soft::new(first, left, top, -place(dx, time), -place(dy, time), size);
                let other =
                    Soft::new(second, left, top, place(dx, 1.0 - time), place(dy, 1.0 - time), size);
                avx2::run(Lay {
                    sums: &mut sums[at..],
                    wide,
                    from: [one, other],
                    share,
                    window: &self.window,
                    size,
                    skip: part as usize,
                });
            }
        }
        for (y, row) in out.chunks_mut(stride).take(height).enumerate() {
            let sums = &sums[(y + size) * wide + size..][..width];
            for (out, sum) in row.iter_mut().zip(sums) {
                // 10 bits of the window, 8 of the time and 8 of the place.
                *out = ((sum + (1 << 17)) >> 18) as u8;
            }
        }
    }
}

/// A block between the samples of a level.
#[derive(Clone, Copy)]
struct Soft<'a> {
    samples: &'a [u8],
    stride: usize,
    /// How much the four samples around each place count, together 256.
    taps: [u32; 4],
}

impl<'a> Soft<'a> {
    fn new(level: &'a Level, left: i32, top: i32, dx: i32, dy: i32, size: usize) -> Self {
        let start = level.block(left + (dx >> 4), top + (dy >> 4), size + 1);
        let (right, low) = ((dx & 15) as u32, (dy & 15) as u32);
        let taps =
            [(16 - right) * (16 - low), right * (16 - low), (16 - right) * low, right * low];
        Soft { samples: &level.samples[start..], stride: level.stride, taps }
    }
}

struct Lay<'a> {
    sums: &'a mut [u32],
    wide: usize,
    from: [Soft<'a>; 2],
    share: u32,
    window: &'a [u16; WINDOW * WINDOW],
    size: usize,
    skip: usize,
}

impl Kernel for Lay<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Lay { sums, wide, from: [one, other], share, window, size, skip } = self;
        let of = |soft: &Soft, y: usize, out: &mut [u32; WINDOW]| {
            let above = &soft.samples[y * soft.stride..][..size + 1];
            let below = &soft.samples[(y + 1) * soft.stride..][..size + 1];
            let [a, b, c, d] = soft.taps;
            for (x, out) in out.iter_mut().enumerate().take(size) {
                *out = u32::from(above[x]) * a
                    + u32::from(above[x + 1]) * b
                    + u32::from(below[x]) * c
                    + u32::from(below[x + 1]) * d;
            }
        };
        let (mut first, mut second) = ([0; WINDOW], [0; WINDOW]);
        for y in 0..size {
            of(&one, y, &mut first);
            of(&other, y, &mut second);
            let sums = &mut sums[y * wide..][..size];
            let window = &window[(y * skip + skip / 2) * WINDOW..][..WINDOW];
            for (x, sum) in sums.iter_mut().enumerate() {
                let own = (first[x] * (256 - share) + second[x] * share) >> 8;
                *sum += own * u32::from(window[x * skip + skip / 2]);
            }
        }
    }
}
