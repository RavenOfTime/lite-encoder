//! What a picture says in front of its coefficients: which blocks are coded
//! (7.3), how the macroblocks are predicted (7.4), their vectors (7.5), and the
//! level of each block (7.6).

use super::bits::Bits;
use super::header::{damaged, FrameHeader};
use super::layout::{Blocks, Layout, Place};
use super::tables::{Mode, LONGEST_RUN, LONG_RUNS, MACROBLOCK_ORDER, MODE_SCHEMES, SHORT_RUNS, VECTORS};
use crate::Error;

/// What a block is predicted from: nothing, the last picture, the golden one.
/// These are also the kinds of blocks that DC is predicted among (7.8.1).
pub const NOTHING: u8 = 0;
pub const PREVIOUS: u8 = 1;
pub const GOLDEN: u8 = 2;
/// The block is not coded and stays what it was.
pub const NOT_CODED: u8 = 3;
/// There is no block here.
pub const OUTSIDE: u8 = 4;

/// In halves of a sample of luma, up and to the right.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vector {
    pub x: i8,
    pub y: i8,
}

/// The vectors of the four blocks of luma: the lower two, then the upper two.
pub type Vectors = [Vector; 4];

/// All of it for one picture.
#[derive(Default, Debug)]
pub struct Syntax {
    /// What each block is predicted from.
    pub sources: [Blocks<u8>; 3],
    /// The blocks that are coded, in coded order.
    pub coded: [Vec<Place>; 3],
    /// Where each row of superblocks starts in them, and where the last one ends.
    pub rows: [Vec<u32>; 3],
    /// Of the macroblocks, row by row.
    pub vectors: Vec<Vectors>,
    /// Which of the picture's levels a coded block has, plane after plane in
    /// coded order. Empty if there is only one.
    pub levels: Vec<u8>,
    /// Which superblocks are coded in part, and which as a whole.
    kinds: Vec<u8>,
}

/// Bits that are written as runs (7.2).
struct Runs<'a, 'b, const LONG: bool> {
    bits: &'a mut Bits<'b>,
    left: u32,
    value: bool,
    /// Whether the value of the next run is written out.
    is_new: bool,
}

impl<'a, 'b, const LONG: bool> Runs<'a, 'b, LONG> {
    fn new(bits: &'a mut Bits<'b>) -> Self {
        Runs { bits, left: 0, value: false, is_new: true }
    }

    #[inline]
    fn next(&mut self) -> bool {
        if self.left == 0 {
            self.start();
        }
        self.left -= 1;
        self.value
    }

    fn start(&mut self) {
        self.value = if self.is_new { self.bits.flag() } else { !self.value };
        let runs: &[(u32, u32)] = if LONG { &LONG_RUNS } else { &SHORT_RUNS };
        let (least, more) = runs[self.bits.ones(runs.len() as u32 - 1) as usize];
        self.left = least + self.bits.read(more);
        self.is_new = LONG && self.left == LONGEST_RUN;
    }
}

impl Syntax {
    /// Reads everything up to the coefficients.
    pub fn read(&mut self, bits: &mut Bits, header: &FrameHeader, layout: &Layout) -> Result<(), Error> {
        if header.is_key {
            for plane in 0..3 {
                self.sources[plane].reset(layout.planes[plane], NOTHING, OUTSIDE);
                self.coded[plane].clone_from(&layout.order[plane]);
                let in_row = layout.planes[plane].superblock_columns();
                self.rows[plane].clear();
                self.rows[plane].extend(layout.superblocks[plane].iter().step_by(in_row));
            }
        } else {
            self.read_coded(bits, layout);
            self.read_modes(bits, layout);
        }
        self.read_levels(bits, header.level_count);
        // A picture that ends here has no coefficients. No encoder writes that.
        if bits.missing() > 0 {
            return Err(damaged("a picture ends before its coefficients"));
        }
        Ok(())
    }

    /// Nothing is coded: the last picture stays.
    pub fn read_coded(&mut self, bits: &mut Bits, layout: &Layout) {
        const NONE: u8 = 0;
        const ALL: u8 = 1;
        const PART: u8 = 2;
        self.kinds.clear();
        let mut runs = Runs::<true>::new(bits);
        self.kinds.extend((0..layout.superblock_count()).map(|_| if runs.next() { PART } else { NONE }));
        let mut runs = Runs::<true>::new(bits);
        for kind in self.kinds.iter_mut().filter(|kind| **kind != PART) {
            *kind = if runs.next() { ALL } else { NONE };
        }
        let mut runs = Runs::<false>::new(bits);
        let mut kinds = self.kinds.iter();
        for plane in 0..3 {
            let (sources, coded) = (&mut self.sources[plane], &mut self.coded[plane]);
            sources.reset(layout.planes[plane], NOT_CODED, OUTSIDE);
            coded.clear();
            self.rows[plane].clear();
            let in_row = layout.planes[plane].superblock_columns();
            for (number, (range, kind)) in layout.superblocks[plane].windows(2).zip(&mut kinds).enumerate() {
                if number % in_row == 0 {
                    self.rows[plane].push(coded.len() as u32);
                }
                let blocks = &layout.order[plane][range[0] as usize..range[1] as usize];
                let first = coded.len();
                match *kind {
                    ALL => coded.extend_from_slice(blocks),
                    PART => coded.extend(blocks.iter().filter(|_| runs.next())),
                    _ => {}
                }
                for &place in &coded[first..] {
                    let at = sources.at_place(place);
                    sources.values[at] = PREVIOUS;
                }
            }
            self.rows[plane].push(coded.len() as u32);
        }
    }

    fn read_modes(&mut self, bits: &mut Bits, layout: &Layout) {
        self.vectors.clear();
        self.vectors.resize(layout.columns * layout.rows, Vectors::default());
        // All modes come first, then all vectors.
        let scheme = bits.read(3) as usize;
        let mut alphabet = Mode::ALL;
        if scheme == 0 {
            for mode in Mode::ALL {
                alphabet[bits.read(3) as usize] = mode;
            }
        } else if scheme < 7 {
            alphabet = MODE_SCHEMES[scheme - 1];
        }
        let mut modes = std::mem::take(&mut self.kinds);
        modes.clear();
        modes.extend(layout.macroblocks.iter().map(|&place| {
            // One without coded luma has no mode.
            if self.luma(place).iter().all(|&at| self.sources[0].values[at] == NOT_CODED) {
                return Mode::Still as u8;
            }
            let number = if scheme == 7 { bits.read(3) } else { bits.ones(7) };
            alphabet[number as usize] as u8
        }));

        let is_plain = bits.flag();
        let mut read = || -> Vector {
            bits.fill();
            let mut part = || {
                if is_plain {
                    let size = bits.read(5) as i8;
                    return if bits.flag() { -size } else { size };
                }
                let (value, length) = VECTORS[bits.peek(8) as usize];
                bits.skip(length.into());
                value
            };
            Vector { x: part(), y: part() }
        };
        let [mut last, mut last_but_one] = [Vector::default(); 2];
        for (&place, &mode) in layout.macroblocks.iter().zip(&modes) {
            let mode = Mode::ALL[usize::from(mode)];
            let vectors = match mode {
                Mode::Still | Mode::Intra | Mode::Golden => Vectors::default(),
                Mode::GoldenMoved => [read(); 4],
                Mode::Last => [last; 4],
                Mode::Moved | Mode::LastButOne => {
                    let vector = if mode == Mode::Moved { read() } else { last_but_one };
                    (last, last_but_one) = (vector, last);
                    [vector; 4]
                }
                Mode::Four => {
                    let mut newest = last;
                    // Blocks that are not coded count as not moved.
                    let vectors = self.luma(place).map(|at| {
                        if self.sources[0].values[at] == NOT_CODED {
                            return Vector::default();
                        }
                        newest = read();
                        newest
                    });
                    (last, last_but_one) = (newest, last);
                    vectors
                }
            };
            self.vectors[usize::from(place.y) * layout.columns + usize::from(place.x)] = vectors;
            match mode {
                Mode::Intra => self.set_source(place, layout, NOTHING),
                Mode::Golden | Mode::GoldenMoved => self.set_source(place, layout, GOLDEN),
                _ => {}
            }
        }
        self.kinds = modes;
    }

    /// Where the four blocks of luma of a macroblock are, the lower two first.
    #[inline(always)]
    fn luma(&self, place: Place) -> [usize; 4] {
        let first = self.sources[0].at(2 * usize::from(place.x), 2 * usize::from(place.y));
        let above = first + self.sources[0].stride;
        [first, first + 1, above, above + 1]
    }

    /// Sets what the coded blocks of a macroblock are predicted from.
    fn set_source(&mut self, place: Place, layout: &Layout, source: u8) {
        for (plane, sources) in self.sources.iter_mut().enumerate() {
            let (across, down) = if plane == 0 { (0, 0) } else { layout.chroma_shifts };
            let (columns, rows) = (2 >> across, 2 >> down);
            for (x, y) in MACROBLOCK_ORDER.map(|(x, y)| (usize::from(x), usize::from(y))) {
                if x < columns && y < rows {
                    let at = sources.at(usize::from(place.x) * columns + x, usize::from(place.y) * rows + y);
                    if sources.values[at] != NOT_CODED {
                        sources.values[at] = source;
                    }
                }
            }
        }
    }

    fn read_levels(&mut self, bits: &mut Bits, count: usize) {
        self.levels.clear();
        if count == 1 {
            return;
        }
        self.levels.resize(self.coded.iter().map(Vec::len).sum(), 0);
        for number in 0..count as u8 - 1 {
            let mut runs = Runs::<true>::new(bits);
            for level in self.levels.iter_mut().filter(|level| **level == number) {
                *level += u8::from(runs.next());
            }
        }
    }
}
