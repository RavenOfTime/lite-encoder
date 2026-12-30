//! From differences to coefficients and back: the transforms, and choosing the
//! coefficients that are worth their bits.
//!
//! The standard has the inverse transforms only (RFC 6386, 14.3 and 14.4). With
//! `M` for the matrix of one pass of the inverse DCT, `M` times its transpose is
//! four times the identity, and the whole of it is `M Y M' / 8`. So `M' X M / 2`
//! takes the differences `X` to coefficients `Y`, twice as large as those of a
//! transform that keeps the sum of squares. The transform of the means works the
//! same way.

use super::tokens::{state_after, TokenPrices, AT_START, MOST};
use crate::avx2::{self, Kernel};
use crate::codec::vp8::tokens::ZIGZAG_Y2;
use crate::codec::vp8::transform::{inverse_dct, times_cos, times_sin};

/// The values of a 4x4 block, row by row.
pub type Block = [i16; 16];

/// Four lines of four blocks side by side.
pub type Lines = [[i16; 16]; 4];

/// The order coefficients are coded in.
pub const ORDER: [u8; 16] = ZIGZAG_Y2;

/// One pass of the forward DCT for 16 columns.
#[inline(always)]
fn pass(rows: &Lines) -> Lines {
    let mut out = [[0; 16]; 4];
    for i in 0..16 {
        let [x0, x1, x2, x3] = [rows[0][i], rows[1][i], rows[2][i], rows[3][i]];
        let (a, b) = (x0 + x3, x1 + x2);
        let (c, d) = (x1 - x2, x0 - x3);
        out[0][i] = a + b;
        out[1][i] = times_cos(d) + times_sin(c);
        out[2][i] = a - b;
        out[3][i] = times_sin(d) - times_cos(c);
    }
    out
}

/// Turns each of the four blocks on its side. A row of a block is one number of 64
/// bits, and parts of those change places: that takes no moves between the lanes of
/// a register, which the compiler is not good at.
#[inline(always)]
fn turn(rows: &Lines) -> Lines {
    let mut rows = rows.map(|row| {
        let four = |x: usize| (0..4).fold(0, |all, i| all | u64::from(row[4 * x + i] as u16) << (16 * i));
        [four(0), four(1), four(2), four(3)]
    });
    let mut swap = |a: usize, b: usize, bits: u32, low: u64| {
        let [upper, lower] = rows.get_disjoint_mut([a, b]).expect("two of four");
        for (upper, lower) in upper.iter_mut().zip(lower) {
            let changed = (*upper >> bits ^ *lower) & low;
            *lower ^= changed;
            *upper ^= changed << bits;
        }
    };
    swap(0, 2, 32, 0xffff_ffff);
    swap(1, 3, 32, 0xffff_ffff);
    swap(0, 1, 16, 0xffff_0000_ffff);
    swap(2, 3, 16, 0xffff_0000_ffff);
    rows.map(|row| {
        let mut out = [0; 16];
        for (four, bits) in out.as_chunks_mut::<4>().0.iter_mut().zip(row) {
            *four = [0, 16, 32, 48].map(|at| (bits >> at) as i16);
        }
        out
    })
}

/// The coefficients of four blocks of differences.
#[inline(always)]
pub fn forward(differences: &Lines) -> [Block; 4] {
    // Times 8, for exactness.
    let mut rows = *differences;
    rows.as_flattened_mut().iter_mut().for_each(|x| *x <<= 3);
    let rows = turn(&pass(&rows));
    let mut sums = pass(&rows);
    sums.as_flattened_mut().iter_mut().for_each(|x| *x = (*x + 8) >> 4);
    apart(&turn(&sums))
}

/// Four lines of four blocks, by block.
#[inline(always)]
pub fn apart(lines: &Lines) -> [Block; 4] {
    let mut blocks = [[0; 16]; 4];
    for (y, line) in lines.iter().enumerate() {
        for (block, four) in blocks.iter_mut().zip(line.as_chunks::<4>().0) {
            block.as_chunks_mut::<4>().0[y] = *four;
        }
    }
    blocks
}

/// The other way.
#[inline(always)]
pub fn together(blocks: &[Block; 4]) -> Lines {
    let mut lines = [[0; 16]; 4];
    for (y, line) in lines.iter_mut().enumerate() {
        for (four, block) in line.as_chunks_mut::<4>().0.iter_mut().zip(blocks) {
            *four = block.as_chunks::<4>().0[y];
        }
    }
    lines
}

/// The coefficients of the first coefficients of the luma blocks (14.3).
pub fn forward_y2(means: &Block) -> Block {
    let pass = |[x0, x1, x2, x3]: [i32; 4]| {
        let (a, b, c, d) = (x0 + x3, x1 + x2, x1 - x2, x0 - x3);
        [a + b, d + c, a - b, d - c]
    };
    let mut rows = [[0; 4]; 4];
    for column in 0..4 {
        let sums = pass([0, 4, 8, 12].map(|row| i32::from(means[row + column])));
        for (row, sum) in rows.iter_mut().zip(sums) {
            row[column] = sum;
        }
    }
    let mut output = [0; 16];
    for (row, out) in rows.into_iter().zip(output.as_chunks_mut::<4>().0) {
        *out = pass(row).map(|sum| ((sum + i32::from(sum < 0)) >> 1) as i16);
    }
    output
}

/// How the coefficients of a kind of block are divided: the first one, then the
/// others.
#[derive(Clone, Copy, Debug)]
pub struct Steps {
    factors: Block,
    /// 65536 divided by them.
    inverses: [u16; 16],
    /// Half of them.
    halves: [u16; 16],
    /// How much the square of an error counts in a score: the sum over the
    /// samples is a quarter of that over the coefficients, and a sixteenth for the
    /// means.
    scale: i64,
}

/// Scores have the squared error of a sample times this.
const UNIT: i64 = 4096;

impl Steps {
    pub fn new([first, others]: [i16; 2], is_y2: bool) -> Self {
        let by_place = |i: usize| if i == 0 { first } else { others };
        Steps {
            factors: std::array::from_fn(by_place),
            inverses: std::array::from_fn(|i| 65536u32.div_ceil(by_place(i) as u32) as u16),
            halves: std::array::from_fn(|i| by_place(i) as u16 / 2),
            scale: UNIT / if is_y2 { 16 } else { 4 },
        }
    }

    /// The sizes of the coefficients, divided and rounded.
    #[inline(always)]
    fn divide<const N: usize>(&self, blocks: &[Block; N]) -> [[u16; 16]; N] {
        let (halves, inverses) = ([self.halves; N], [self.inverses; N]);
        let factors = halves.as_flattened().iter().zip(inverses.as_flattened());
        let mut sizes = [[0; 16]; N];
        for ((size, value), (half, &inverse)) in
            sizes.as_flattened_mut().iter_mut().zip(blocks.as_flattened()).zip(factors)
        {
            let rounded = u32::from(value.unsigned_abs() + half);
            *size = ((rounded * u32::from(inverse)) >> 16) as u16;
        }
        sizes
    }

    #[inline(always)]
    pub fn multiply(&self, values: &Block) -> Block {
        let mut products = *values;
        products.iter_mut().zip(&self.factors).for_each(|(value, &factor)| *value = value.wrapping_mul(factor));
        products
    }
}

/// The coefficients of a block, and what [`Judge::choose`] needs to know of them.
#[derive(Clone, Copy, Default)]
pub struct Prepared {
    pub block: Block,
    /// Their sizes, divided and rounded.
    divided: [u16; 16],
    /// The sum of their squares.
    squares: i64,
    /// The same without those that are 0 when divided: what coding the block gains
    /// at most.
    gain: i64,
}

impl Prepared {
    pub fn new(block: Block, steps: &Steps) -> Self {
        let mut prepared = [Prepared::default()];
        Prepared::fill(&mut prepared, &[block], steps);
        prepared[0]
    }

    /// All of them at once: short loops one by one are not made into vectors.
    #[inline(always)]
    fn fill<const N: usize>(to: &mut [Prepared; N], blocks: &[Block; N], steps: &Steps) {
        let divided = steps.divide(blocks);
        let mut kept = *blocks;
        for (value, &size) in kept.as_flattened_mut().iter_mut().zip(divided.as_flattened()) {
            *value = if size == 0 { 0 } else { *value };
        }
        // No more than 2^30 in all: the transform does not add to the squares of
        // the differences but for a factor of four.
        let sums = |blocks: &[Block; N]| {
            let mut squares = [[0; 16]; N];
            for (square, &x) in squares.as_flattened_mut().iter_mut().zip(blocks.as_flattened()) {
                *square = i32::from(x) * i32::from(x);
            }
            squares.map(|squares| i64::from(squares.into_iter().fold(0, i32::wrapping_add)))
        };
        let (squares, gains) = (sums(blocks), sums(&kept));
        for (i, to) in to.iter_mut().enumerate() {
            *to = Prepared {
                block: blocks[i],
                divided: divided[i],
                squares: squares[i],
                gain: gains[i],
            };
        }
    }

    /// The part of a score that it takes to leave all of them out.
    #[inline(always)]
    pub fn error(&self, steps: &Steps) -> i64 {
        self.squares * steps.scale
    }

    /// Without the first one, which is returned.
    #[inline(always)]
    pub fn take_mean(&mut self) -> i16 {
        let mean = std::mem::take(&mut self.block[0]);
        let square = i64::from(mean) * i64::from(mean);
        self.squares -= square;
        if std::mem::take(&mut self.divided[0]) != 0 {
            self.gain -= square;
        }
        mean
    }
}

/// Finds the coefficients that are worth it: a score is the sum of the squared
/// errors of the samples, times [`UNIT`], and `lambda` for each 256th of a bit.
#[derive(Clone, Copy)]
pub struct Judge<'a> {
    pub prices: &'a TokenPrices,
    pub lambda: i64,
}

/// The coefficients of a block, in the order they are coded in.
#[derive(Clone, Copy, Default)]
pub struct Chosen {
    pub values: Block,
    pub is_filled: bool,
}

/// What [`Judge::choose`] has found.
#[derive(Clone, Copy, Default)]
pub struct Found {
    pub score: i64,
    /// The last coefficient that is not 0, and which of its two sizes.
    last: Option<(u8, u8)>,
    /// The two sizes for each coefficient, and which of those before it they go on
    /// from.
    sizes: [[u16; 2]; 16],
    from: [[bool; 2]; 16],
}

impl Found {
    /// The coefficients themselves.
    pub fn collect(&self, prepared: &Prepared) -> Chosen {
        let mut chosen = Chosen::default();
        if let Some((last, way)) = self.last {
            chosen.is_filled = true;
            let mut way = usize::from(way);
            for n in (0..=usize::from(last)).rev() {
                let size = self.sizes[n][way] as i16;
                let is_negative = prepared.block[usize::from(ORDER[n])] < 0;
                chosen.values[n] = if is_negative { -size } else { size };
                way = usize::from(self.from[n][way]);
            }
        }
        chosen
    }
}

/// One end of a path through the coefficients.
#[derive(Clone, Copy, Default)]
struct End {
    score: i64,
    state: usize,
}

impl Judge<'_> {
    /// A score that no choice of coefficients gets below.
    #[inline(always)]
    pub fn least(&self, prepared: &Prepared, steps: &Steps, kind: usize, first: usize) -> i64 {
        let least = self.prices.least_of[kind][first & 1];
        let filled = (prepared.squares - prepared.gain) * steps.scale + self.lambda * i64::from(least);
        filled.min(prepared.squares * steps.scale)
    }

    /// The coefficients with the best score, from `first` on.
    ///
    /// What one costs depends on the size of the one before it, so all paths are
    /// followed: for each coefficient there are two sizes that make sense, and for
    /// each of them only the best way to get there matters.
    pub fn choose(
        &self,
        prepared: &Prepared,
        steps: &Steps,
        kind: usize,
        first: usize,
        context: u8,
        found: &mut Found,
    ) {
        let start = if context == 0 { AT_START } else { usize::from(context) };
        let (classes, ends) = (&self.prices.classes[kind], &self.prices.ends[kind]);
        let whole = prepared.squares * steps.scale;
        let bits = u32::from(ends[first][start & 3]);
        found.last = None;
        found.score = whole + self.lambda * i64::from(bits);
        let least = i64::from(self.prices.least[kind][first & 1][start & 3]) - i64::from(bits);
        if prepared.gain == 0 || prepared.gain * steps.scale <= self.lambda * least {
            return;
        }
        let divided = |n: usize| prepared.divided[usize::from(ORDER[n]) & 15];
        let mut last = 15;
        while divided(last) == 0 {
            last -= 1;
        }
        let mut path = End { score: whole, state: start };
        // The other one, unless there is only one.
        let mut other: Option<End> = None;
        let sizes = &mut found.sizes[..=last];
        let places = sizes.iter_mut().zip(&mut found.from).zip(classes.iter().zip(&ends[1..])).enumerate();
        for (n, ((sizes, from), (classes, ends))) in places.skip(first) {
            let upper = divided(n).min(MOST as u16);
            // Which path is better to go on from with a size of this class.
            let choose = |class: u8| {
                let class = usize::from(class & 15);
                let step =
                    |path: &End| path.score + self.lambda * i64::from(classes[path.state & 3][class]);
                let one = step(&path);
                match &other {
                    None => (one, false),
                    Some(other) => {
                        let two = step(other);
                        if two < one { (two, true) } else { (one, false) }
                    }
                }
            };
            if upper == 0 {
                let (score, way) = choose(0);
                (sizes[0], from[0]) = (0, way);
                path = End { score, state: 0 };
                other = None;
                continue;
            }
            let place = usize::from(ORDER[n]) & 15;
            let (size, factor) = (i64::from(prepared.block[place].unsigned_abs()), i64::from(steps.factors[place]));
            let mut new = [End::default(); 2];
            for way in 0..2 {
                let value = upper - way as u16;
                let known = self.prices.sizes[usize::from(value) & MOST];
                let (score, which) = choose(known.class);
                let product = i64::from(value) * factor;
                // How much less the square of the error is than that of the whole.
                let gain = product * (product - 2 * size) * steps.scale;
                let score = score + gain + self.lambda * i64::from(known.extra);
                let state = state_after(value.into());
                new[way] = End { score, state };
                sizes[way] = value;
                from[way] = which;
                if value > 0 {
                    let all = score + self.lambda * i64::from(ends[state & 3]);
                    if all < found.score {
                        found.score = all;
                        found.last = Some((n as u8, way as u8));
                    }
                }
            }
            path = new[0];
            other = Some(new[1]);
        }
    }
}

/// From the coded order to that of the rows.
pub fn in_rows(values: &Block) -> Block {
    let mut rows = [0; 16];
    for (&place, &value) in ORDER.iter().zip(values) {
        rows[usize::from(place)] = value;
    }
    rows
}

/// Compares four blocks side by side with what was guessed.
pub struct Forward<'a> {
    pub source: [&'a [u8; 16]; 4],
    pub guess: [&'a [u8; 16]; 4],
    pub steps: &'a Steps,
    pub to: &'a mut [Prepared; 4],
}

impl Kernel for Forward<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let mut lines = [[0; 16]; 4];
        for ((line, source), guess) in lines.iter_mut().zip(self.source).zip(self.guess) {
            for i in 0..16 {
                line[i] = i16::from(source[i]) - i16::from(guess[i]);
            }
        }
        let blocks = forward(&lines);
        Prepared::fill(self.to, &blocks, self.steps);
    }
}

/// Adds the differences of four blocks side by side to the samples in `lines`.
pub fn add(blocks: &[Block; 4], lines: &mut [[u8; 16]; 4]) {
    struct Add<'a>(&'a [Block; 4], &'a mut [[u8; 16]; 4]);
    impl Kernel for Add<'_> {
        type Output = ();
        #[inline(always)]
        fn run(self) {
            let differences = inverse_dct(&together(self.0));
            for (line, differences) in self.1.iter_mut().zip(&differences) {
                for (sample, &difference) in line.iter_mut().zip(differences) {
                    *sample = i16::from(*sample).wrapping_add(difference).clamp(0, 255) as u8;
                }
            }
        }
    }
    avx2::run(Add(blocks, lines));
}

/// Adds the differences of one block to its samples.
pub fn add_one(block: &Block, lines: &mut [[u8; 4]; 4]) {
    let mut rows = [[0; 4]; 4];
    rows.as_flattened_mut().copy_from_slice(block);
    for (line, differences) in lines.iter_mut().zip(&inverse_dct(&rows)) {
        for (sample, &difference) in line.iter_mut().zip(differences) {
            *sample = i16::from(*sample).wrapping_add(difference).clamp(0, 255) as u8;
        }
    }
}
