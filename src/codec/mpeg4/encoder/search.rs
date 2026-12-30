//! Where a block of a picture comes from in another one.

use super::blocks::Samples;
use super::codes::motion_length;
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::cost::{average, sad, Block};
use crate::codec::encode_common::plane::Plane;
use crate::codec::mpeg4::motion::{put_halves, put_quarters, Target, Vector, Way};

/// How far outside a picture a block may begin. Its last samples can be 17
/// further, so the planes have a margin of more than both together.
pub const OUTSIDE: i32 = 24;
pub const MARGIN: usize = 48;

/// What the bits of a vector cost, in the measure of a sum of differences.
pub struct Costs {
    /// By how far a part of it is from the predicted one, from the furthest to
    /// one side to the furthest to the other.
    parts: Vec<u16>,
    middle: i32,
}

impl Costs {
    /// `price` is what a bit costs.
    pub fn new(f_code: u32, price: f32) -> Self {
        // Both parts of a difference are less than half of the ring.
        let middle = 32 << f_code;
        let cost = |difference| (motion_length(difference, f_code) as f32 * price) as u16;
        Self { parts: (-middle..=middle).map(cost).collect(), middle }
    }

    #[inline(always)]
    pub fn of(&self, vector: Vector, near: Vector) -> u32 {
        let part = |i: usize| {
            let at = i32::from(vector[i]) - i32::from(near[i]) + self.middle;
            u32::from(self.parts.get(at as usize).copied().unwrap_or(u16::MAX))
        };
        part(0) + part(1)
    }
}

/// The vectors that can be used, in whole samples: from the first to the last
/// across, and the same down.
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    pub from: [i32; 2],
    pub to: [i32; 2],
    /// The same without a limit to how long a vector is.
    near: [[i32; 2]; 2],
    /// Vectors count halves of a sample with 1, and quarters with 2.
    shift: u32,
}

impl Bounds {
    /// For a macroblock at (`x`, `y`) of a picture of this size. `reach` is how
    /// many samples a vector can go up or to the left. It is a little less to the
    /// other side.
    pub fn new(at: (i32, i32), size: (usize, usize), reach: i32, shift: u32) -> Self {
        let first = [-at.0 - OUTSIDE, -at.1 - OUTSIDE];
        let last = [size.0 as i32 - at.0 + OUTSIDE - 16, size.1 as i32 - at.1 + OUTSIDE - 16];
        Self {
            from: first.map(|part| part.max(-reach)),
            to: last.map(|part| part.min(reach - 1)),
            near: [first, last],
            shift,
        }
    }

    /// The same if only a vector of 0 can be used.
    pub fn without_vectors(self) -> Self {
        Self { from: [0; 2], to: [0; 2], ..self }
    }

    /// The whole samples of a vector.
    #[inline(always)]
    fn place(&self, vector: Vector) -> [i32; 2] {
        vector.map(|part| i32::from(part) >> self.shift)
    }

    #[inline(always)]
    fn vector(&self, place: [i32; 2]) -> Vector {
        place.map(|part| (part << self.shift) as i16)
    }

    #[inline(always)]
    fn has(&self, [x, y]: [i32; 2]) -> bool {
        (self.from[0]..=self.to[0]).contains(&x) && (self.from[1]..=self.to[1]).contains(&y)
    }

    /// The same for a vector that may be longer than one that is sent.
    pub fn is_near(&self, vector: Vector) -> bool {
        let place = self.place(vector);
        (0..2).all(|i| (self.near[0][i]..=self.near[1][i]).contains(&place[i]))
    }

    /// Whether a vector stays inside with what it needs beyond the block.
    #[inline(always)]
    pub fn has_parts(&self, vector: Vector) -> bool {
        let more = (1 << self.shift) - 1;
        self.has(self.place(vector)) && self.has(self.place(vector.map(|part| part + more)))
    }
}

/// A search for one macroblock.
pub struct Search<'a> {
    pub source: &'a Samples,
    pub plane: &'a Plane,
    /// Where the macroblock is, in samples.
    pub at: (i32, i32),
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
    pub cost: u32,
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
    /// In half samples.
    pub vector: Vector,
    /// The error of the best place in whole samples.
    pub whole_error: u32,
}

/// How many steps a search may take.
const STEPS: usize = 24;

/// Four places to look at together, in whole samples.
type Places = [[i32; 2]; 4];

impl Search<'_> {
    fn luma(&self) -> &[u8; 256] {
        self.source.first_chunk().expect("it begins with the luma")
    }

    /// The best of `best` and four places. The same place several times does not
    /// matter.
    #[inline(always)]
    fn look(&self, best: Best, places: &Places) -> Best {
        let mut prices = [u32::MAX; 4];
        let mut offsets = [self.plane.offset(self.at.0, self.at.1); 4];
        for (i, &[x, y]) in places.iter().enumerate() {
            if self.bounds.has([x, y]) {
                prices[i] = self.costs.of(self.bounds.vector([x, y]), self.near);
                offsets[i] = self.plane.offset(self.at.0 + x, self.at.1 + y);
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
        let Plane { samples, stride, .. } = self.plane;
        avx2::run(Errors { luma: self.luma(), samples, stride: *stride, offsets })
    }

    /// The error of the macroblock where it is, and the best of that and a few
    /// more places.
    pub fn first(&self, starts: &[Vector; 3]) -> (u32, Best) {
        let still = self.plane.offset(self.at.0, self.at.1);
        let mut offsets = [still; 4];
        let mut places = [[0; 2]; 4];
        for (i, start) in starts.iter().enumerate() {
            let place = self.bounds.place(*start);
            if self.bounds.has(place) {
                places[i + 1] = place;
                offsets[i + 1] = self.plane.offset(self.at.0 + place[0], self.at.1 + place[1]);
            }
        }
        let errors = self.errors(offsets);
        let mut best = Best { cost: u32::MAX, error: 0, place: [0; 2] };
        for (error, place) in errors.into_iter().zip(places) {
            let cost = error + self.costs.of(self.bounds.vector(place), self.near);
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
            best = self.look(best, &starts.map(|start| self.bounds.place(start)));
        }
        for _ in 0..STEPS {
            let [x, y] = best.place;
            best = self.look(best, &[[x, y - 1], [x - 1, y], [x + 1, y], [x, y + 1]]);
            if best.place == [x, y] {
                break;
            }
        }
        self.halves(best)
    }

    /// Looks between the samples around the best place.
    fn halves(&self, Best { cost, error, place }: Best) -> Found {
        let whole = self.bounds.vector(place);
        let mut best = Found { cost, error, vector: whole, whole_error: error };
        let bounds = &self.bounds;
        let is_inside = (0..2).all(|i| place[i] > bounds.from[i] && place[i] < bounds.to[i]);
        if !is_inside {
            return best;
        }
        let Plane { samples, stride, .. } = self.plane;
        let from = self.plane.offset(self.at.0 + place[0] - 1, self.at.1 + place[1] - 1);
        let kernel = Halves { luma: self.luma(), samples: &samples[from..], stride: *stride };
        let ([left, right, up, down], corner) = avx2::run(kernel);
        // Of the four places between four samples the one between the better
        // sides is nearly always the best.
        let step = [if left < right { -1 } else { 1 }, if up < down { -1 } else { 1 }];
        let places = [([-1, 0], left), ([1, 0], right), ([0, -1], up), ([0, 1], down), (step, corner)];
        let half = 1 << (bounds.shift - 1);
        for (step, error) in places {
            let vector = [whole[0] + half * step[0], whole[1] + half * step[1]];
            let cost = error + self.costs.of(vector, self.near);
            if cost < best.cost {
                best = Found { cost, error, vector, ..best };
            }
        }
        if bounds.shift == 2 {
            return self.quarters(best, Found { cost, error, vector: whole, whole_error: error });
        }
        best
    }

    /// Goes on in quarter samples from the best place in half samples, or from the
    /// whole one. What lies between the samples is made as a decoder does it.
    fn quarters(&self, found: Found, whole: Found) -> Found {
        let look = |best: Found, vector: Vector| -> Found {
            let price = self.costs.of(vector, self.near);
            if vector == whole.vector || price >= best.cost {
                return best;
            }
            let mut samples = [0; 256];
            let target = Target { samples: &mut samples, stride: 16, size: (16, 16) };
            let way = Way { is_quarter: true, ..Way::default() };
            predict_luma(target, self.plane, self.at, vector, way);
            let error = avx2::run(Difference(self.luma(), &samples));
            let cost = error + price;
            if cost < best.cost { Found { cost, error, vector, ..best } } else { best }
        };
        let mut best = look(whole, found.vector);
        for step in [2, 1] {
            let [x, y] = best.vector;
            for (across, down) in [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let vector = [x + step * across, y + step * down];
                if vector != found.vector && self.bounds.has_parts(vector) {
                    best = look(best, vector);
                }
            }
        }
        best
    }

    /// Looks for one of the four blocks of luma, starting from the vector of the
    /// whole macroblock and from others.
    pub fn part(&self, block: usize, near: Vector, starts: &[Vector]) -> Found {
        let (x, y) = (8 * (block % 2), 8 * (block / 2));
        let source = Block::new(&self.source[16 * y + x..256], 16);
        let at = (self.at.0 + x as i32, self.at.1 + y as i32);
        let error = |vector: Vector| -> u32 {
            let mut samples = [0; 64];
            let target = Target { samples: &mut samples, stride: 8, size: (8, 8) };
            let way = Way { is_quarter: self.bounds.shift == 2, ..Way::default() };
            predict_luma(target, self.plane, at, vector, way);
            sad::<8>(source, Block::new(&samples, 8), 8)
        };
        let look = |best: Found, vector: Vector| -> Found {
            let price = self.costs.of(vector, near);
            if price >= best.cost || !self.bounds.has_parts(vector) {
                return best;
            }
            let error = error(vector);
            if error + price < best.cost { Found { cost: error + price, error, vector, ..best } } else { best }
        };
        let mut best = Found { cost: u32::MAX, error: u32::MAX, vector: starts[0], whole_error: u32::MAX };
        for (i, &start) in starts.iter().enumerate() {
            if !starts[..i].contains(&start) {
                best = look(best, start);
            }
        }
        for (step, count) in [(1 << self.bounds.shift, 4), (2, 2), (1, 2)] {
            for _ in 0..count {
                let [x, y] = best.vector;
                for vector in [[x, y - step], [x - step, y], [x + step, y], [x, y + step]] {
                    best = look(best, vector);
                }
                if best.vector == [x, y] {
                    break;
                }
            }
        }
        best
    }
}

/// Predicts a block of luma at `at` from the place in `plane` that a vector says.
#[inline(always)]
pub fn predict_luma(target: Target, plane: &Plane, at: (i32, i32), vector: Vector, way: Way) {
    let [x, y] = vector.map(i32::from);
    let from = |shift: u32| &plane.samples[plane.offset(at.0 + (x >> shift), at.1 + (y >> shift))..];
    if !way.is_quarter {
        put_halves(target, from(1), plane.stride, [x & 1 != 0, y & 1 != 0], way);
    } else if (x | y) & 3 == 0 {
        put_halves(target, from(2), plane.stride, [false; 2], way);
    } else {
        put_quarters(target, from(2), plane.stride, [x & 3, y & 3].map(|part| part as usize), way);
    }
}

/// How far the luma of two macroblocks is apart.
pub struct Difference<'a>(pub &'a [u8; 256], pub &'a [u8; 256]);

impl Kernel for Difference<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        for (a, b) in self.0.as_chunks::<32>().0.iter().zip(self.1.as_chunks::<32>().0) {
            sum += difference(a, b);
            // Otherwise the compiler adds up column by column.
            std::hint::black_box(());
        }
        sum
    }
}

/// Sixteen samples of each of two rows, which together fill one register.
#[inline(always)]
fn pair<const FROM: usize>(first: &[u8], second: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    out[..16].copy_from_slice(&first[FROM..FROM + 16]);
    out[16..].copy_from_slice(&second[FROM..FROM + 16]);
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

/// The sums of the differences between the luma of a macroblock and four places
/// of a picture.
struct Errors<'a> {
    luma: &'a [u8; 256],
    samples: &'a [u8],
    stride: usize,
    offsets: [usize; 4],
}

impl Kernel for Errors<'_> {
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
            for line in luma.as_chunks::<32>().0 {
                let (rows, next) = rest.split_at(2 * stride);
                rest = next;
                let (first, second) = rows.split_at(stride);
                all += difference(line, &pair::<0>(first, second));
            }
            *sum = all;
        }
        sums
    }
}

/// The same for the places half a sample to the left, to the right, above and
/// below, and for the best corner of those. The samples begin one to the left
/// and one above.
struct Halves<'a> {
    luma: &'a [u8; 256],
    samples: &'a [u8],
    stride: usize,
}

impl Kernel for Halves<'_> {
    type Output = ([u32; 4], u32);

    #[inline(always)]
    fn run(self) -> ([u32; 4], u32) {
        let Self { luma, samples, stride } = self;
        // Saves a check for each row.
        assert!((18..1 << 20).contains(&stride));
        let luma = luma.as_chunks::<16>().0;
        let mut sums = [0; 4];
        let mut rows = samples.chunks(stride).map(|row| row.first_chunk::<18>().expect("a row is longer"));
        let mut next = || rows.next().expect("there are two more than of the block");
        let (mut above, mut here) = (next(), next());
        for line in luma {
            let below = next();
            let middle = row_from::<1>(here);
            for (sum, other) in sums.iter_mut().zip([
                row_from::<0>(here),
                row_from::<2>(here),
                row_from::<1>(above),
                row_from::<1>(below),
            ]) {
                let mut mean = [0; 16];
                average(middle, other, &mut mean);
                *sum += difference(line, &mean);
            }
            (above, here) = (here, below);
        }
        let [left, right, up, down] = sums;
        let from = usize::from(left >= right) + if up < down { 0 } else { stride };
        let mut rows = samples[from..].chunks(stride).map(|row| row.first_chunk::<18>().expect("a row is longer"));
        let mut next = || rows.next().expect("there is one more than of the block");
        let mut here = next();
        let mut corner = 0;
        for line in luma {
            let below = next();
            let mut means = [[0; 16]; 3];
            let [first, second, mean] = &mut means;
            average(row_from::<0>(here), row_from::<1>(below), first);
            average(row_from::<1>(here), row_from::<0>(below), second);
            // Not rounded quite as a decoder does it, but close enough to choose.
            average(first, second, mean);
            corner += difference(line, mean);
            here = below;
        }
        (sums, corner)
    }
}

#[inline(always)]
fn row_from<const AT: usize>(row: &[u8; 18]) -> &[u8; 16] {
    row[AT..].first_chunk().expect("at most two are left out")
}
