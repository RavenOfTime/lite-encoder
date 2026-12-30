//! Coding the rows of a picture, several at the same time.
//!
//! A macroblock needs the one to the left and those above and to the upper right,
//! so each row follows the one above it at a short distance. All that goes from
//! one to the next is what [`Side`] has.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::macroblock::{code_hidden, Around, Choice, Coder, IntraPrices, Quantizer, Samples, Side, Tries};
use super::segments::Segments;
use super::tokens::{Counts, Decision, TokenPrices};

/// A picture in 4:2:0.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub width: usize,
    pub height: usize,
    pub planes: [&'a [u8]; 3],
    pub strides: [usize; 3],
    /// The macroblocks that nobody sees, row by row, if there are any.
    pub hidden: Option<&'a [bool]>,
}

impl Source<'_> {
    pub fn columns(&self) -> usize {
        self.width.div_ceil(16)
    }

    pub fn rows(&self) -> usize {
        self.height.div_ceil(16)
    }

    pub fn is_hidden(&self, column: usize, row: usize) -> bool {
        self.hidden.is_some_and(|hidden| hidden[row * self.columns() + column])
    }

    /// The macroblock at this place. Samples outside of the picture are those
    /// next to them inside.
    pub fn macroblock(&self, column: usize, row: usize) -> Samples {
        let mut samples = [[0; 16]; 24];
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        for (y, line) in samples[..16].iter_mut().enumerate() {
            let from = (16 * row + y).min(self.height - 1) * self.strides[0];
            copy(&self.planes[0][from..][..self.width], 16 * column, line);
        }
        for (y, line) in samples[16..].iter_mut().enumerate() {
            let from = (8 * row + y).min(height - 1);
            let (blue, red) = line.split_at_mut(8);
            copy(&self.planes[1][from * self.strides[1]..][..width], 8 * column, blue);
            copy(&self.planes[2][from * self.strides[2]..][..width], 8 * column, red);
        }
        samples
    }
}

#[inline]
fn copy(line: &[u8], from: usize, to: &mut [u8]) {
    let there = &line[from..line.len().min(from + to.len())];
    let last = there[there.len() - 1];
    let (inside, outside) = to.split_at_mut(there.len());
    inside.copy_from_slice(there);
    outside.fill(last);
}

/// A row that is done.
#[derive(Default)]
pub struct Row {
    pub tape: Vec<Decision>,
    pub choices: Vec<Choice>,
    pub counts: Counts,
}

/// How many macroblocks are handed to the next row at a time.
const GROUP: usize = 4;

/// The lower sides of the macroblocks of a row, as they get done.
struct Link(Vec<OnceLock<[Side; GROUP]>>);

impl Link {
    fn new(columns: usize) -> Self {
        Link((0..columns.div_ceil(GROUP)).map(|_| OnceLock::new()).collect())
    }

    fn get(&self, column: usize) -> &Side {
        &self.0[column / GROUP].wait()[column % GROUP]
    }
}

/// What all rows have in common.
pub struct Job<'a> {
    pub source: Source<'a>,
    pub segments: &'a Segments,
    pub quantizers: &'a [Quantizer; 4],
    pub prices: &'a TokenPrices,
    pub modes: &'a IntraPrices,
    pub tries: Tries,
    /// How many bits each macroblock may take to say how it is predicted, taken
    /// over its row. Beyond that all its blocks are predicted in the same way.
    pub mode_bits: Option<f32>,
}

impl Job<'_> {
    /// Codes one row. `above` is the one above it, if there is one, and `link` takes
    /// what the next one needs.
    fn code(&self, row: usize, above: Option<&Link>, link: &Link) -> Row {
        let columns = self.source.columns();
        let segments = &self.segments.map[row * columns..][..columns];
        let mut used = 0.0;
        let mut done = Row { choices: Vec::with_capacity(columns), ..Row::default() };
        let top = Side::outside(127);
        let mut left = Side::outside(129);
        // Above the picture it is 127 in the corner too, to its left 129 (12.2).
        let mut corner = if row == 0 { [127; 3] } else { [129; 3] };
        let mut group = [top; GROUP];
        for column in 0..columns {
            let side = above.map_or(&top, |link| link.get(column));
            let beside = match above {
                Some(link) if column + 1 < columns => link.get(column + 1).luma[..4].try_into().expect("four"),
                Some(_) => [side.luma[15]; 4],
                None => [127; 4],
            };
            let around = Around { above: side, left: &left, corner, beside, inside: (row > 0, column > 0) };
            let segment = segments[column];
            let (mut choice, below, right) = if self.source.is_hidden(column, row) {
                let (choice, side) = code_hidden(&around);
                (choice, side, side)
            } else {
                let source = self.source.macroblock(column, row);
                let is_frugal = self.mode_bits.is_some_and(|bits| used > bits * column as f32);
                let tries = if is_frugal { Tries { blocks: 0, ..self.tries } } else { self.tries };
                let quantizer = &self.quantizers[usize::from(segment)];
                Coder { quantizer, prices: self.prices, modes: self.modes, tries }.code(&source, &around, &mut done.tape)
            };
            if self.mode_bits.is_some() {
                used += choice.mode_bits(side.modes, left.modes);
            }
            corner = [side.luma[15], side.chroma[0][7], side.chroma[1][7]];
            left = right;
            choice.segment = segment;
            done.choices.push(choice);
            group[column % GROUP] = below;
            if column % GROUP == GROUP - 1 || column == columns - 1 {
                // Only this row fills it.
                let _ = link.0[column / GROUP].set(group);
            }
        }
        done.counts.see(&done.tape);
        done
    }

    /// Codes all rows, on up to `threads` threads.
    pub fn run(&self, threads: usize) -> Vec<Row> {
        let rows = self.source.rows();
        let links: Vec<Link> = (0..rows).map(|_| Link::new(self.source.columns())).collect();
        // They are started in this order, so that the one above has been before.
        in_parallel(rows, threads, |row| {
            self.code(row, row.checked_sub(1).map(|above| &links[above]), &links[row])
        })
    }
}

/// What `work` makes of the numbers up to `count`, on up to `threads` threads. The
/// lower ones are started first.
pub fn in_parallel<T: Default + Send>(count: usize, threads: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let done: Vec<Mutex<T>> = (0..count).map(|_| Mutex::default()).collect();
    let help = || loop {
        let number = next.fetch_add(1, Ordering::Relaxed);
        let Some(place) = done.get(number) else { break };
        *place.lock().unwrap_or_else(PoisonError::into_inner) = work(number);
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(count) {
            scope.spawn(help);
        }
        help();
    });
    done.into_iter().map(|one| one.into_inner().unwrap_or_else(PoisonError::into_inner)).collect()
}
