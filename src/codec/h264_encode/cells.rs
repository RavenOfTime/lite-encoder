//! What the macroblocks of a picture leave behind for those that come after.
//!
//! Rows of macroblocks are coded at the same time, each a little behind the
//! one above. A macroblock is handed over once, complete, and never changes
//! afterwards. Rows count how far they are, and nobody asks for a macroblock
//! that is not there yet.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use super::arith::Contexts;
use super::crew::stumble;
use super::macroblock::Record;
use super::planes::Mv;

/// A macroblock as those to the right and below see it.
#[derive(Debug, Clone)]
pub(super) struct Cell {
    pub(super) record: Record,
    /// Its lowest row of samples, not deblocked: intra prediction uses them.
    pub(super) luma: [u8; 16],
    pub(super) chroma: [[u8; 8]; 2],
}

/// After how many macroblocks of a row the next one takes over its contexts.
/// Fewer know too little, and more keep the next row waiting. Against
/// contexts that are always right, which only one thread can have, 2 cost
/// 0.7 % of the bits, 4 cost 0.4 %, and 8 hardly less. Nor does it help to
/// begin with what the picture before had learnt.
pub(super) const LEARNT_FROM: usize = 4;

/// A row that has to wait does so until the one above is this many macroblocks
/// further than it must be, so that going on is worth a thread's while.
const LEAD: usize = 6;

/// The macroblocks of one picture.
#[derive(Debug)]
pub(super) struct Cells {
    cells: Vec<OnceLock<Cell>>,
    /// By row: the contexts for the row below to start with. CAVLC has none.
    contexts: Vec<OnceLock<Option<Contexts>>>,
    /// By row: how many of its macroblocks are there.
    reached: Vec<AtomicUsize>,
    width: usize,
    /// By how many pictures those in list 0 are shown earlier.
    distances: Vec<i32>,
}

impl Cells {
    pub(super) fn new(width: usize, height: usize) -> Self {
        Cells {
            cells: std::iter::repeat_with(OnceLock::new).take(width * height).collect(),
            contexts: std::iter::repeat_with(OnceLock::new).take(height).collect(),
            reached: std::iter::repeat_with(AtomicUsize::default).take(height).collect(),
            width,
            distances: Vec::new(),
        }
    }

    /// Takes everything back, for a picture with these [`Self::distances`].
    pub(super) fn clear(&mut self, distances: Vec<i32>) {
        self.distances = distances;
        self.cells.iter_mut().for_each(|cell| *cell = OnceLock::new());
        self.contexts.iter_mut().for_each(|contexts| *contexts = OnceLock::new());
        self.reached.iter_mut().for_each(|reached| *reached.get_mut() = 0);
    }

    pub(super) fn publish(&self, x: usize, y: usize, cell: Cell, contexts: Option<&Contexts>) {
        stumble();
        // Nobody else codes this macroblock, so there is none yet.
        let _ = self.cells[y * self.width + x].set(cell);
        if x + 1 == LEARNT_FROM.min(self.width) {
            let _ = self.contexts[y].set(contexts.cloned());
        }
        self.reached[y].store(x + 1, Ordering::SeqCst);
    }

    /// Whether everything is there that the macroblock at (`x`, `y`) needs of
    /// its picture: the ones above, up to the one to the right.
    pub(super) fn serve(&self, x: usize, y: usize) -> bool {
        self.reach(y, x + 2)
    }

    /// Whether the row `y` can go on from `x`, or begin, and will not have to
    /// wait again right away.
    pub(super) fn serve_well(&self, x: usize, y: usize) -> bool {
        self.reach(y, LEAD + if x == 0 { LEARNT_FROM } else { x + 2 })
    }

    fn reach(&self, y: usize, count: usize) -> bool {
        y == 0 || self.reached[y - 1].load(Ordering::SeqCst) >= count.min(self.width)
    }

    /// A macroblock that whoever asks has seen before.
    pub(super) fn record(&self, x: usize, y: usize) -> &Record {
        self.get(y * self.width + x).unwrap_or(&Record::EMPTY)
    }

    pub(super) fn get(&self, address: usize) -> Option<&Record> {
        self.cells.get(address)?.get().map(|cell| &cell.record)
    }

    /// Where a macroblock moved, and in how many pictures.
    pub(super) fn movement(&self, address: usize) -> Option<(Mv, i32)> {
        let (reference, mv) = self.get(address)?.moves[0].of(5)?;
        Some((mv, *self.distances.get(reference as usize)?))
    }

    /// Which quarters of a macroblock stayed where they were in the nearest
    /// picture, as far as their outer corners tell, spec 8.4.1.2.2.
    pub(super) fn still(&self, address: usize) -> [bool; 4] {
        let Some(record) = self.get(address) else { return [false; 4] };
        let [first, second] = &record.moves;
        [0, 3, 12, 15].map(|corner| {
            let moved = first.of(corner).or_else(|| second.of(corner));
            moved.is_some_and(|(reference, mv)| reference == 0 && mv.x.abs() <= 1 && mv.y.abs() <= 1)
        })
    }

    /// A macroblock that [`Self::serve`] said is there.
    pub(super) fn cell(&self, x: usize, y: usize) -> &Cell {
        self.cells[y * self.width + x].get().expect("asked for only when it is there")
    }

    /// The contexts that a row starts the one below it with.
    pub(super) fn contexts(&self, y: usize) -> Option<Contexts> {
        self.contexts[y].get().cloned().flatten()
    }

    /// Fills up a row that will not be finished, so that the others can be.
    pub(super) fn give_up(&self, y: usize) {
        let empty = Cell { record: Record::EMPTY, luma: [0; 16], chroma: [[0; 8]; 2] };
        for cell in &self.cells[y * self.width..][..self.width] {
            let _ = cell.set(empty.clone());
        }
        let _ = self.contexts[y].set(None);
        self.reached[y].store(self.width, Ordering::SeqCst);
    }
}
