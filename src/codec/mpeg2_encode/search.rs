//! Where a block of a picture comes from in another one.

use super::blocks::Samples;
use super::codes::motion_length;
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::cost::average;
use crate::codec::encode_common::plane::Plane;

/// How far something moved to the right and down, in half samples.
pub type Vector = [i32; 2];

/// Samples around the planes, so that whole rows of a block at the edge can be
/// read with one more on each side. Nothing is predicted from them.
pub const MARGIN: usize = 16;

/// What the bits of a vector cost, in the measure of a sum of differences.
pub struct Costs {
    /// For both parts, by how far they are from the predicted one, from the
    /// furthest to one side to the furthest to the other.
    parts: [Vec<u16>; 2],
    /// What a vector of 0 costs, if there is another way to say that.
    pub still: Option<u32>,
}

impl Costs {
    /// `price` is what a bit costs.
    pub fn new(f_code: [u32; 2], price: f32, still: Option<u32>) -> Self {
        let parts = f_code.map(|f_code| {
            // Both parts of a difference are less than half of the ring.
            let most = 16 << f_code;
            let cost = |difference| (motion_length(difference, f_code) as f32 * price) as u16;
            (-most..=most).map(cost).collect()
        });
        Self { parts, still }
    }

    #[inline(always)]
    pub fn of(&self, vector: Vector, near: Vector) -> u32 {
        if let (Some(still), [0, 0]) = (self.still, vector) {
            return still;
        }
        let part = |i: usize| {
            let costs = &self.parts[i];
            let at = vector[i] - near[i] + costs.len() as i32 / 2;
            u32::from(costs.get(at as usize).copied().unwrap_or(u16::MAX))
        };
        part(0) + part(1)
    }
}

/// The vectors that can be used, in whole samples: from the first to the last
/// across, and the same down. All samples of the prediction have to lie in the
/// picture.
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    pub from: [i32; 2],
    pub to: [i32; 2],
}

impl Bounds {
    /// For a block of this `size` at `at` in a plane of the size `all`. `reach` is
    /// how many samples a vector can go up or to the left. It is a little less to
    /// the other side.
    pub fn new(at: [i32; 2], size: [i32; 2], all: [i32; 2], reach: [i32; 2]) -> Self {
        let part = |i: usize| ((-at[i]).max(-reach[i]), (all[i] - size[i] - at[i]).min(reach[i] - 1));
        let (across, down) = (part(0), part(1));
        Self { from: [across.0, down.0], to: [across.1, down.1] }
    }

    #[inline(always)]
    fn has(&self, [x, y]: [i32; 2]) -> bool {
        (self.from[0]..=self.to[0]).contains(&x) && (self.from[1]..=self.to[1]).contains(&y)
    }

    /// Whether a vector stays inside with the samples it needs beyond the block.
    #[inline(always)]
    pub fn has_halves(&self, vector: Vector) -> bool {
        self.has(vector.map(|part| part >> 1)) && self.has(vector.map(|part| (part + 1) >> 1))
    }

    /// The nearest vector that can be used.
    #[inline(always)]
    pub fn nearest(&self, vector: Vector) -> Vector {
        std::array::from_fn(|i| vector[i].clamp(2 * self.from[i], 2 * self.to[i].max(self.from[i])))
    }
}

/// The lines of a plane, or of one of its fields, that a block can come from.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub samples: &'a [u8],
    pub stride: usize,
    /// Where the block is that a vector of 0 means.
    pub at: usize,
}

impl<'a> View<'a> {
    /// The place in `plane` of a block at column `x` and row `y`.
    #[inline(always)]
    pub fn new(plane: &'a Plane, x: i32, y: i32) -> Self {
        Self { samples: &plane.samples, stride: plane.stride, at: plane.offset(x, y) }
    }

    /// Where the block is that `place` means, in whole samples.
    #[inline(always)]
    fn offset(&self, [x, y]: [i32; 2]) -> usize {
        (self.at as i32 + y * self.stride as i32 + x) as usize
    }

    /// The samples from there on.
    #[inline(always)]
    pub fn from(&self, place: [i32; 2]) -> &'a [u8] {
        &self.samples[self.offset(place)..]
    }
}

/// A search for one block of luma, 16 samples wide.
pub struct Search<'a, const LINES: usize> {
    pub source: &'a [[u8; 16]; LINES],
    pub view: View<'a>,
    pub bounds: Bounds,
    pub costs: &'a Costs,
    /// What its vector is coded against.
    pub near: Vector,
    /// With an error that is not above this no more places are tried.
    pub good: u32,
}

/// The best place so far.
#[derive(Debug, Clone, Copy)]
pub struct Best {
    cost: u32,
    error: u32,
    /// In whole samples.
    place: [i32; 2],
}

/// What a search ends with.
#[derive(Debug, Clone, Copy, Default)]
pub struct Found {
    /// The error and what the vector costs.
    pub cost: u32,
    pub error: u32,
    pub vector: Vector,
    /// The error of the best place in whole samples.
    pub whole_error: u32,
}

/// How many steps a search may take.
const STEPS: usize = 24;

/// Four places to look at together, in whole samples.
type Places = [[i32; 2]; 4];

#[inline(always)]
fn whole(vector: Vector) -> [i32; 2] {
    vector.map(|part| part >> 1)
}

impl<const LINES: usize> Search<'_, LINES> {
    #[inline(always)]
    fn price(&self, place: [i32; 2]) -> u32 {
        self.costs.of(place.map(|part| 2 * part), self.near)
    }

    /// The best of `best` and four places. The same place several times does not
    /// matter.
    #[inline(always)]
    fn look(&self, best: Best, places: &Places) -> Best {
        let mut prices = [u32::MAX; 4];
        let mut offsets = [self.view.at; 4];
        for (i, &place) in places.iter().enumerate() {
            if self.bounds.has(place) {
                prices[i] = self.price(place);
                offsets[i] = self.view.offset(place);
            }
        }
        let errors = self.errors(offsets);
        let mut best = best;
        for i in 0..4 {
            let cost = errors[i].saturating_add(prices[i]);
            if cost < best.cost {
                best = Best { cost, error: errors[i], place: places[i] };
            }
        }
        best
    }

    #[inline(always)]
    fn errors(&self, offsets: [usize; 4]) -> [u32; 4] {
        let View { samples, stride, .. } = self.view;
        avx2::run(Errors { luma: self.source, samples, stride, offsets })
    }

    /// The error of the block where it is, and the best of that and a few more
    /// places.
    pub fn first(&self, starts: &[Vector; 3]) -> (u32, Best) {
        let mut offsets = [self.view.at; 4];
        let mut places = [[0; 2]; 4];
        for (i, start) in starts.iter().enumerate() {
            let place = whole(self.bounds.nearest(*start));
            places[i + 1] = place;
            offsets[i + 1] = self.view.offset(place);
        }
        let errors = self.errors(offsets);
        let mut best = Best { cost: u32::MAX, error: 0, place: [0; 2] };
        for (error, place) in errors.into_iter().zip(places) {
            let cost = error + self.price(place);
            if cost < best.cost {
                best = Best { cost, error, place };
            }
        }
        (errors[0], best)
    }

    /// Goes on from the best of the first places. `starts` are more of them, for
    /// when none of those was any good.
    pub fn whole(&self, mut best: Best, starts: &[Vector; 4]) -> Found {
        if best.error > self.good {
            best = self.look(best, &starts.map(|start| whole(self.bounds.nearest(start))));
        }
        best = self.descend(best);
        if best.error > self.good {
            let further = self.descend(self.spread(best));
            // Something that is a little better at a place far away is there by
            // chance, and leads those astray that start from it.
            if further.cost < best.cost / 10 * 9 {
                best = further;
            }
        }
        self.halves(best)
    }

    /// Looks around in circles that become smaller.
    fn spread(&self, mut best: Best) -> Best {
        let mut far = 12;
        while far > 1 {
            let [x, y] = best.place;
            best = self.look(best, &[[x, y - far], [x - far, y], [x + far, y], [x, y + far]]);
            if best.place == [x, y] {
                let far = far * 3 / 4;
                let corners = [[x - far, y - far], [x + far, y - far], [x - far, y + far], [x + far, y + far]];
                best = self.look(best, &corners);
            }
            if best.place == [x, y] {
                far /= 2;
            }
        }
        best
    }

    /// Goes step by step to where it gets no better.
    #[inline(always)]
    fn descend(&self, mut best: Best) -> Best {
        for _ in 0..STEPS {
            let [x, y] = best.place;
            best = self.look(best, &[[x, y - 1], [x - 1, y], [x + 1, y], [x, y + 1]]);
            if best.place == [x, y] {
                break;
            }
        }
        best
    }

    /// Looks between the samples around the best place.
    fn halves(&self, Best { cost, error, place }: Best) -> Found {
        let vector = place.map(|part| 2 * part);
        let mut best = Found { cost, error, vector, whole_error: error };
        let bounds = &self.bounds;
        // To the left and up, to the right and down.
        let has = [0, 1].map(|i| [place[i] > bounds.from[i], place[i] < bounds.to[i]]);
        let View { samples, stride, .. } = self.view;
        let from = self.view.offset([place[0] - 1, place[1] - 1]);
        let kernel = Halves { luma: self.source, samples: &samples[from..], stride, has };
        let ([left, right, up, down], corner) = avx2::run(kernel);
        // Of the four places between four samples the one between the better
        // sides is nearly always the best.
        let step = [if left < right { -1 } else { 1 }, if up < down { -1 } else { 1 }];
        for (step, error) in [([-1, 0], left), ([1, 0], right), ([0, -1], up), ([0, 1], down), (step, corner)] {
            if error >= best.cost {
                continue;
            }
            let vector = [vector[0] + step[0], vector[1] + step[1]];
            let cost = error + self.costs.of(vector, self.near);
            if cost < best.cost {
                best = Found { cost, error, vector, ..best };
            }
        }
        best
    }
}

/// The sum of the differences between two blocks of luma.
pub fn luma_error(a: &Samples, b: &Samples) -> u32 {
    fn luma(samples: &Samples) -> &[[u8; 16]; 16] {
        samples.first_chunk().expect("it comes first")
    }
    avx2::run(Difference(luma(a), luma(b)))
}

struct Difference<'a>(&'a [[u8; 16]; 16], &'a [[u8; 16]; 16]);

impl Kernel for Difference<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        let pairs = self.0.as_flattened().as_chunks::<32>().0.iter().zip(self.1.as_flattened().as_chunks().0);
        for (a, b) in pairs {
            sum += difference::<32>(a, b);
            // Otherwise the compiler adds up column by column.
            std::hint::black_box(());
        }
        sum
    }
}

/// Sixteen samples of each of two rows, which together fill one register.
#[inline(always)]
fn pair(first: &[u8], second: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    out[..16].copy_from_slice(&first[..16]);
    out[16..].copy_from_slice(&second[..16]);
    out
}

/// How far two rows are apart.
#[inline(always)]
pub fn difference<const N: usize>(a: &[u8; N], b: &[u8; N]) -> u32 {
    let mut sum = 0;
    for i in 0..N {
        sum += u32::from(a[i].abs_diff(b[i]));
    }
    sum
}

/// The sums of the differences between a block of luma and four places of a
/// picture.
struct Errors<'a, const LINES: usize> {
    luma: &'a [[u8; 16]; LINES],
    samples: &'a [u8],
    stride: usize,
    offsets: [usize; 4],
}

impl<const LINES: usize> Kernel for Errors<'_, LINES> {
    type Output = [u32; 4];

    #[inline(always)]
    fn run(self) -> [u32; 4] {
        let Self { luma, samples, stride, offsets } = self;
        // Saves a check for each row.
        assert!((16..1 << 20).contains(&stride));
        let mut sums = [0; 4];
        for (sum, offset) in sums.iter_mut().zip(offsets) {
            // The margin makes sure that there is a whole stride after the last row.
            let mut rest = &samples[offset..];
            // Not in its place before it is complete: that would go through memory
            // for each row.
            let mut all = 0;
            for lines in luma.as_flattened().as_chunks::<32>().0 {
                let (rows, next) = rest.split_at(2 * stride);
                rest = next;
                let (first, second) = rows.split_at(stride);
                all += difference(lines, &pair(first, second));
            }
            *sum = all;
        }
        sums
    }
}

/// The same for the places half a sample to the left, to the right, above and
/// below, and for the best corner of those. The samples begin one to the left
/// and one above. Places that do not count are infinitely bad.
struct Halves<'a, const LINES: usize> {
    luma: &'a [[u8; 16]; LINES],
    samples: &'a [u8],
    stride: usize,
    /// Which of them count.
    has: [[bool; 2]; 2],
}

impl<const LINES: usize> Kernel for Halves<'_, LINES> {
    type Output = ([u32; 4], u32);

    #[inline(always)]
    fn run(self) -> ([u32; 4], u32) {
        let Self { luma, samples, stride, has } = self;
        // Saves a check for each row.
        assert!((18..1 << 20).contains(&stride));
        let mut sums = [0; 4];
        let mut rows = samples.chunks(stride).map(|row| row.first_chunk::<18>().expect("a row is longer"));
        let mut next = || rows.next().expect("there are two more than of the block");
        let (mut above, mut here) = (next(), next());
        for line in luma {
            let below = next();
            let middle = row_from::<1, _>(here);
            for (sum, other) in sums.iter_mut().zip([
                row_from::<0, _>(here),
                row_from::<2, _>(here),
                row_from::<1, _>(above),
                row_from::<1, _>(below),
            ]) {
                let mut mean = [0; 16];
                average(middle, other, &mut mean);
                *sum += difference(line, &mean);
            }
            (above, here) = (here, below);
        }
        for (sum, has) in sums.iter_mut().zip(has.as_flattened()) {
            if !has {
                *sum = u32::MAX;
            }
        }
        let [left, right, up, down] = sums;
        if left.min(right) == u32::MAX || up.min(down) == u32::MAX {
            return (sums, u32::MAX);
        }
        let from = usize::from(left >= right) + if up < down { 0 } else { stride };
        let mut rows = samples[from..].chunks(stride).map(|row| row.first_chunk::<17>().expect("a row is longer"));
        let mut next = || rows.next().expect("there is one more than of the block");
        let mut here = next();
        let mut corner = 0;
        for line in luma {
            let below = next();
            let mut means = [[0; 16]; 3];
            let [first, second, mean] = &mut means;
            average(row_from::<0, _>(here), row_from::<1, _>(below), first);
            average(row_from::<1, _>(here), row_from::<0, _>(below), second);
            // Not rounded quite as a decoder does it, but close enough to choose.
            average(first, second, mean);
            corner += difference(line, mean);
            here = below;
        }
        (sums, corner)
    }
}

#[inline(always)]
fn row_from<const AT: usize, const SIZE: usize>(row: &[u8; SIZE]) -> &[u8; 16] {
    row[AT..].first_chunk().expect("at most two are left out")
}
