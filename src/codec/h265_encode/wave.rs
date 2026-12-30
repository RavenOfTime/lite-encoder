//! Coding pictures with several threads.
//!
//! Three things go on at once. Rows of coding tree blocks are decided like a
//! wave: each row stays two blocks behind the one above, which is what wavefront
//! parallel processing in the standard is made for (spec 6.3 and 9.3.1). Behind
//! the wave one thread at a time runs the filters over finished rows and makes
//! them ready to predict from. After that a row can be written, each as a
//! substream of its own. As soon as enough rows are ready, the wave of the next
//! picture can begin.
//!
//! A row that has to wait does not keep a thread: it is put aside, and the
//! thread looks for something else, in this picture or in the next one. Any
//! thread can go on with the row later.
//!
//! None of it depends on who does what when, so the stream is the same for any
//! number of threads.
//!
//! # Why this cannot deadlock
//!
//! Nobody waits in the middle of a piece of work. While a picture is not done,
//! there is something in it that can be done, or somebody is at it: the topmost
//! row that is not finished needs nothing but finished ones, and those of the
//! pictures before. A panic does not change that: [`Mishap`] catches it, and
//! the row is filled up.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::bins::{Contexts, RowWriter, Start, Tally, Tape};
use super::bits::append_escaped;
use super::block::{Block, Type};
use super::crew::{stumble, Desk as Notices, Mishap, Piece, Work};
use super::deblock::deblock;
use super::decide::{Decider, Desk, Expected, Habits, Sheet, Tools};
use super::field::Side;
use super::grid::{Cell, Edge, Grid, ACROSS_TREE};
use super::picture::{copy_row, Canvas, Reference, BEHIND};
use super::plane::Picture;
use super::price::Price;
use super::sao::{self, Correction, Region};
use super::search::Reach;
use super::strip::Strip;
use super::syntax::Rules;
use super::vectors::{Cited, Lists, Move, Moves};
use crate::codec::frame_threads::Stash;

/// What is used again from picture to picture.
#[derive(Default)]
pub(super) struct Spares {
    tapes: Stash<Tape>,
    strips: Stash<Strip>,
    buffers: Stash<Vec<u8>>,
}

/// What a picture is made of.
pub(super) struct Ingredients {
    pub(super) source: Arc<Picture>,
    /// The size of the picture as it is coded.
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) rules: Rules,
    pub(super) tools: Tools,
    pub(super) prices: Arc<Vec<Price>>,
    /// The quantizer in the slice header, and those of each 16x16 block if they
    /// have their own.
    pub(super) qp: u8,
    pub(super) quantizers: Option<Vec<u8>>,
    /// Whether no levels are coded at all, and everything in the largest blocks.
    pub(super) blank: bool,
    /// The pictures that this one is predicted from.
    pub(super) lists: Lists,
    /// What becomes of this picture, if another one may be predicted from it,
    /// and of its motion.
    pub(super) target: Option<Arc<Reference>>,
    pub(super) moves: Arc<Moves>,
}

impl Ingredients {
    /// How far down in another picture blocks of the row that ends at luma line
    /// `bottom` may begin: what has to be there of it, and the last line.
    ///
    /// The farther away the picture is, the farther things may have moved. The
    /// row cannot be begun before the other picture is finished to there.
    fn part_of(&self, cited: &Cited, bottom: usize) -> (usize, i32) {
        let far = (cited.distance.unsigned_abs() as usize * 16).clamp(40, 104);
        cited.picture.part_for(bottom + far * self.height.max(1080) / 1080)
    }
}

/// How many blocks were coded in which way, in blocks of 8x8 samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub(super) skipped: u64,
    pub(super) inter: u64,
    pub(super) intra: u64,
    /// Those of them with raw samples.
    pub(super) raw: u64,
    /// Their luma quantizers together.
    pub(super) quantizers: u64,
}

impl Counts {
    fn count(&mut self, blocks: &[Block], grid: &Grid) {
        for block in blocks {
            let area = 1 << (2 * (block.log2_size - 3));
            *match block.kind {
                Type::Skip => &mut self.skipped,
                Type::Inter => &mut self.inter,
                Type::Intra => &mut self.intra,
            } += area;
            self.raw += u64::from(block.raw);
            self.quantizers += area * u64::from(grid.cell(i32::from(block.x) / 4, i32::from(block.y) / 4).qp);
        }
    }

    pub(super) fn all(&self) -> u64 {
        self.skipped + self.inter + self.intra
    }

    pub(super) fn add(&mut self, other: Counts) {
        self.skipped += other.skipped;
        self.inter += other.inter;
        self.intra += other.intra;
        self.raw += other.raw;
        self.quantizers += other.quantizers;
    }
}

/// One attempt at a picture.
pub(super) struct Wave {
    spares: Arc<Spares>,
    from: Ingredients,
    notices: Arc<Notices>,
    /// Width of a coding tree block, and how many there are.
    side: usize,
    columns: usize,
    rows: usize,
    front: Front,
    progress: Mutex<Progress>,
    finisher: Mutex<Finisher>,
    done: AtomicBool,
    mishap: Mishap,
}

/// What rows tell the ones below them.
struct Front {
    /// How many blocks of each row are decided.
    decided: Vec<AtomicUsize>,
    /// The lowest line of each block.
    edges: Vec<OnceLock<Box<Edge>>>,
    /// The contexts that the row below begins with, spec 9.3.2.4.
    starts: Vec<OnceLock<(Contexts, Habits)>>,
}

/// What has been done.
struct Progress {
    /// The next row to begin.
    next: usize,
    /// Rows that had to wait, from the top.
    aside: Vec<Begun>,
    /// Rows that are decided, until the filters have been over them, and then
    /// until they are written.
    decided: Vec<Option<(Strip, Tape, Contexts)>>,
    finished: usize,
    is_finishing: bool,
    to_write: Vec<ToWrite>,
    written: Vec<Option<Row>>,
    count: usize,
    counts: Counts,
}

/// A row that somebody has begun to decide.
struct Begun {
    y: usize,
    /// The next block.
    x: usize,
    first: Contexts,
    contexts: Contexts,
    expected: Expected,
    habits: Habits,
    grid: Grid,
    left: Side,
    strip: Strip,
    tape: Tape,
    moves: Vec<Move>,
    counts: Counts,
}

/// All there is to write about a row.
struct ToWrite {
    y: usize,
    tape: Tape,
    contexts: Contexts,
    corrections: Vec<Correction>,
}

/// A row as it stands in the stream.
#[derive(Debug, Default)]
pub(super) struct Row {
    /// With emulation prevention.
    pub(super) bytes: Vec<u8>,
    /// How many decisions CABAC made.
    pub(super) bins: u64,
}

/// What can be done next.
enum Task {
    /// The index in [`Progress::aside`].
    GoOn(usize),
    Begin,
    Finish,
    Write,
}

/// How many blocks a row goes on for before it looks whether a sleeping thread
/// could go on with the row below.
const TELL_EVERY: usize = 2;

/// Puts the rows of a picture together, filters them, and prepares the picture
/// to predict from.
struct Finisher {
    /// Taken out when the picture is done.
    canvas: Option<Canvas>,
    /// The quantizers of the lowest 8x8 blocks of the row before.
    quantizers: Vec<u8>,
    /// Those of the row before and of this one.
    corrections: [Vec<Correction>; 2],
    /// Contexts for writing corrections: those that a row begins with, and those
    /// for the next one.
    contexts: [Contexts; 2],
}

/// What becomes of a picture.
pub(super) struct Outcome {
    pub(super) canvas: Canvas,
    pub(super) rows: Vec<Row>,
    pub(super) counts: Counts,
}

impl Finisher {
    /// Goes over the next row, from luma line `top` to `bottom`.
    fn row(&mut self, strip: &Strip, from: &Ingredients, (top, bottom): (usize, usize), side: usize) {
        let Some(canvas) = &mut self.canvas else { return };
        let Picture { luma, chroma } = &mut canvas.deblocked;
        copy_row(&strip.picture.luma, luma, top);
        for (from, to) in strip.picture.chroma.iter().zip(&mut *chroma) {
            copy_row(from, to, top / 2);
        }
        deblock(luma, chroma, strip, &self.quantizers, top);
        let lowest = ((bottom - top) / 8 - 1) * self.quantizers.len();
        let count = self.quantizers.len();
        self.quantizers.copy_from_slice(&strip.quantizers[lowest..][..count]);

        self.corrections.swap(0, 1);
        let [above, here] = &mut self.corrections;
        here.clear();
        let is_last = bottom == from.height;
        let measured = bottom - if is_last { 0 } else { BEHIND[0] } - top;
        // One block has nothing above and to the right to begin with, spec 9.3.1.
        let mut contexts = match from.width > side && top > 0 {
            true => self.contexts[1].clone(),
            false => Contexts::new(from.start(), from.qp),
        };
        self.contexts[0] = contexts.clone();
        let price = &from.prices[usize::from(from.qp)];
        for (x, left) in (0..from.width).step_by(side).enumerate() {
            let region = Region { x: left, y: top, width: side.min(from.width - left), height: measured };
            let neighbours = [x.checked_sub(1).map(|x| &here[x]), above.get(x)];
            let mut correction = Correction::default();
            if from.rules.offsets {
                correction = sao::choose(&canvas.deblocked, &from.source, region, neighbours, &contexts, price);
                sao::write(&mut Tally::new(&mut contexts), &correction, [x > 0, top > 0]);
            }
            here.push(correction);
            if x == 1 {
                self.contexts[1] = contexts.clone();
            }
        }
        canvas.correct([above, here], top, bottom, side);
        if let Some(target) = &from.target {
            canvas.give(target);
        }
    }
}

impl Ingredients {
    fn start(&self) -> Start {
        if self.rules.predicted { Start::Inter } else { Start::Intra }
    }
}

impl Wave {
    /// `canvas` is the picture to fill.
    pub(super) fn new(spares: Arc<Spares>, from: Ingredients, mut canvas: Canvas, notices: Arc<Notices>) -> Self {
        canvas.start_over();
        let side = 1 << from.rules.log2_tree;
        let (columns, rows) = (from.width.div_ceil(side), from.height.div_ceil(side));
        let contexts = Contexts::new(from.start(), from.qp);
        let finisher = Finisher {
            canvas: Some(canvas),
            quantizers: vec![0; from.width / 8],
            corrections: [Vec::new(), Vec::new()],
            contexts: [contexts.clone(), contexts],
        };
        let progress = Progress {
            next: 0,
            aside: Vec::new(),
            decided: std::iter::repeat_with(|| None).take(rows).collect(),
            finished: 0,
            is_finishing: false,
            to_write: Vec::new(),
            written: std::iter::repeat_with(|| None).take(rows).collect(),
            count: 0,
            counts: Counts::default(),
        };
        let front = Front {
            decided: std::iter::repeat_with(|| AtomicUsize::new(0)).take(rows).collect(),
            edges: std::iter::repeat_with(OnceLock::new).take(rows * columns).collect(),
            starts: std::iter::repeat_with(OnceLock::new).take(rows).collect(),
        };
        Wave {
            spares,
            from,
            notices,
            side,
            columns,
            rows,
            front,
            progress: Mutex::new(progress),
            finisher: Mutex::new(finisher),
            done: AtomicBool::new(false),
            mishap: Mishap::default(),
        }
    }

    /// Whether everything is done.
    pub(super) fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    /// The result, once it is done.
    pub(super) fn outcome(&self) -> Outcome {
        self.mishap.pass_on();
        let canvas = open(&self.finisher).canvas.take().expect("taken out only here");
        let mut progress = open(&self.progress);
        let rows = progress.written.iter_mut().map(|row| row.take().unwrap_or_default()).collect();
        Outcome { canvas, rows, counts: progress.counts }
    }

    /// Gives back what [`Self::outcome`] had for the rows.
    pub(super) fn put_back(spares: &Spares, rows: Vec<Row>) {
        for row in rows {
            spares.buffers.put(row.bytes);
        }
    }

    /// The most urgent thing that can be done now.
    fn choose(&self, now: &Progress) -> Option<Task> {
        // First what only one thread can do, as all the others may end up
        // waiting for it.
        if !now.is_finishing && now.decided.get(now.finished).is_some_and(Option::is_some) {
            return Some(Task::Finish);
        }
        if let Some(i) = now.aside.iter().position(|begun| self.front.serves(begun.x, begun.y, self.columns)) {
            return Some(Task::GoOn(i));
        }
        if now.next < self.rows && self.front.serves(0, now.next, self.columns) && self.has_sources(now.next) {
            return Some(Task::Begin);
        }
        (!now.to_write.is_empty()).then_some(Task::Write)
    }

    /// Whether the pictures that this one is predicted from are finished as far
    /// as a row needs them.
    fn has_sources(&self, y: usize) -> bool {
        let bottom = (y + 1) * self.side;
        self.from.lists.all().all(|cited| cited.picture.has(self.from.part_of(cited, bottom).0))
    }

    fn report(&self, change: impl FnOnce(&mut Progress)) {
        stumble();
        let mut progress = open(&self.progress);
        change(&mut progress);
        let done = progress.count == self.rows;
        drop(progress);
        if done {
            self.done.store(true, Ordering::SeqCst);
            self.notices.tell_all();
        }
    }

    fn begin(&self, y: usize) -> Begun {
        let start = || (Contexts::new(self.from.start(), self.from.qp), Habits::default());
        let (first, habits) = match y.checked_sub(1) {
            Some(above) if self.columns > 1 => self.front.starts[above].get().cloned().unwrap_or_else(start),
            _ => start(),
        };
        let mut tape = self.spares.tapes.take().unwrap_or_default();
        tape.clear();
        Begun {
            y,
            x: 0,
            contexts: first.clone(),
            first,
            expected: Expected::new(self.from.qp),
            habits,
            grid: Grid::default(),
            left: Side::default(),
            strip: self.spares.strips.take().unwrap_or_else(|| Strip::new(self.from.width, self.side)),
            tape,
            moves: self.from.moves.row(),
            counts: Counts::default(),
        }
    }

    fn reaches(&self, y: usize) -> [Vec<Reach>; 2] {
        let bottom = (y + 1) * self.side;
        self.from.lists.cited.each_ref().map(|list| {
            list.iter().map(|cited| Reach::new(self.from.width, self.from.part_of(cited, bottom).1)).collect()
        })
    }

    fn sheet<'a>(&'a self, reaches: &'a [Vec<Reach>; 2]) -> Sheet<'a> {
        let Ingredients { source, width, height, rules, tools, prices, qp, quantizers, blank, lists, .. } = &self.from;
        Sheet {
            source,
            rules: *rules,
            tools: *tools,
            prices,
            qp: *qp,
            quantizers: quantizers.as_deref(),
            blank: *blank,
            lists,
            reaches,
            width: *width,
            height: *height,
        }
    }

    fn decide(&self, mut begun: Begun, desk: &mut Desk) {
        let (y, columns) = (begun.y, self.columns);
        let reaches = self.reaches(y);
        let sheet = self.sheet(&reaches);
        let went_well = self.mishap.guard(|| {
            while begun.x < columns && self.front.serves(begun.x, y, columns) {
                self.decide_one(&sheet, &mut begun, desk);
                begun.x += 1;
                self.front.decided[y].store(begun.x, Ordering::SeqCst);
                if begun.x.is_multiple_of(TELL_EVERY) {
                    self.notices.tell();
                }
            }
        });
        if went_well.is_none() {
            // Nobody knows what became of the row, and nobody will see it.
            begun.x = columns;
            self.front.give_up(y, columns);
        }
        if begun.x == columns {
            self.from.moves.set(y, std::mem::take(&mut begun.moves));
        }
        self.report(|progress| {
            if begun.x < columns {
                let at = progress.aside.partition_point(|other| other.y < y);
                progress.aside.insert(at, begun);
            } else {
                progress.counts.add(begun.counts);
                progress.decided[y] = Some((begun.strip, begun.tape, begun.first));
            }
        });
    }

    /// Decides the next block of a row.
    fn decide_one(&self, sheet: &Sheet, begun: &mut Begun, desk: &mut Desk) {
        let Begun { x, y, contexts, expected, habits, grid, left, strip, tape, moves, counts, .. } = begun;
        let (x, y, side) = (*x, *y, self.side);
        let above = [0, 1].map(|right| {
            let row = y.checked_sub(1)?;
            (x + right < self.columns).then(|| self.front.edges[row * self.columns + x + right].get().map(|e| &**e))?
        });
        let place = (x * side, y * side);
        let (width, height) = (sheet.width - place.0, sheet.height - place.1);
        grid.go_on(side / 4, x == 0, width / 4, height / 4, above);
        desk.field.go_on(side, above, left);
        let mut decider = Decider {
            sheet,
            desk,
            grid,
            left: place.0,
            top: place.1,
            contexts: contexts.clone(),
            expected: *expected,
            habits: *habits,
        };
        decider.run(tape);
        (*contexts, *expected, *habits) = (decider.contexts, decider.expected, decider.habits);
        *left = desk.field.side(side);
        if x == 1 {
            let _ = self.front.starts[y].set((contexts.clone(), *habits));
        }
        let (width, height) = (width.min(side), height.min(side));
        desk.field.copy_to(&mut strip.picture, place.0, width, height);
        strip.note(place.0, &desk.blocks, grid, y == 0, &self.from.lists.identities);
        counts.count(&desk.blocks, grid);
        if sheet.rules.predicted {
            self.from.moves.note(moves, place.0, grid, &self.from.lists);
        }
        if y + 1 < self.rows {
            let (luma, chroma) = desk.field.bottom(height);
            let edge = Edge { luma, chroma, cells: grid.bottom() };
            let _ = self.front.edges[y * self.columns + x].set(Box::new(edge));
        }
    }

    fn finish(&self, y: usize, strip: Strip, tape: Tape, first: Contexts) {
        let (top, bottom) = (y * self.side, ((y + 1) * self.side).min(self.from.height));
        let mut to_write = ToWrite { y, tape, contexts: first, corrections: Vec::new() };
        self.mishap.guard(|| {
            let mut finisher = open(&self.finisher);
            finisher.row(&strip, &self.from, (top, bottom), self.side);
            to_write.contexts.take_corrections(&finisher.contexts[0]);
            to_write.corrections.clone_from(&finisher.corrections[1]);
        });
        self.spares.strips.put(strip);
        // The next pictures may be waiting for it.
        self.notices.tell();
        self.report(|progress| {
            (progress.finished, progress.is_finishing) = (y + 1, false);
            progress.to_write.push(to_write);
        });
    }

    fn write(&self, row: ToWrite) {
        let ToWrite { y, tape, contexts, corrections } = row;
        let written = self.mishap.guard(|| {
            let writer = RowWriter::new(contexts, self.spares.buffers.take().unwrap_or_default());
            let stream = writer.play(&tape, y + 1 == self.rows, |writer, x| {
                if self.from.rules.offsets {
                    sao::write(writer, &corrections[x], [x > 0, y > 0]);
                }
            });
            let mut bytes = self.spares.buffers.take().unwrap_or_default();
            bytes.clear();
            append_escaped(&mut bytes, &stream.bytes);
            self.spares.buffers.put(stream.bytes);
            Row { bytes, bins: stream.bins }
        });
        self.spares.tapes.put(tape);
        self.report(|progress| {
            progress.written[y] = written;
            progress.count += 1;
        });
    }
}

impl Front {
    /// Whether the rows above are far enough for block `x` of row `y`: past the
    /// one above and to the right.
    fn serves(&self, x: usize, y: usize, columns: usize) -> bool {
        y == 0 || self.decided[y - 1].load(Ordering::SeqCst) >= (x + 2).min(columns)
    }

    /// Lets the rows below go on although nothing came of this one.
    fn give_up(&self, y: usize, columns: usize) {
        let nothing = Edge { luma: [0; 64], chroma: [[0; 32]; 2], cells: [Cell::OUTSIDE; ACROSS_TREE] };
        for edge in &self.edges[y * columns..][..columns] {
            let _ = edge.set(Box::new(nothing.clone()));
        }
        self.decided[y].store(columns, Ordering::SeqCst);
    }
}

impl Work for Wave {
    fn take(self: Arc<Self>) -> Option<Piece> {
        let mut progress = open(&self.progress);
        let now = &mut *progress;
        let piece: Piece = match self.choose(now)? {
            Task::Finish => {
                let y = now.finished;
                let (strip, tape, first) = now.decided[y].take()?;
                now.is_finishing = true;
                drop(progress);
                Box::new(move |_| self.finish(y, strip, tape, first))
            }
            Task::Write => {
                let row = now.to_write.pop()?;
                drop(progress);
                Box::new(move |_| self.write(row))
            }
            Task::GoOn(i) => {
                let begun = now.aside.remove(i);
                drop(progress);
                Box::new(move |locker| self.decide(begun, locker.get()))
            }
            Task::Begin => {
                let y = now.next;
                now.next += 1;
                drop(progress);
                Box::new(move |locker| self.decide(self.begin(y), locker.get()))
            }
        };
        Some(piece)
    }

    fn has_piece(&self) -> bool {
        self.choose(&open(&self.progress)).is_some()
    }
}

/// A panic is dealt with by [`Mishap`], so a lock that a panicking thread held
/// is as good as any other.
fn open<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::super::crew::shaky::STUMBLES;
    use super::super::{Effort, H265Encoder, H265Settings, RateControl};
    use crate::media::{Encoder, Frame};

    /// Noise in some places, movement in others, and now and then a new
    /// scene.
    fn clip() -> Vec<Frame> {
        let plane = |t: usize, width: usize, height: usize| -> Vec<u8> {
            let sample = |i: usize| {
                let (x, y) = (i % width + 3 * t, i / width + 40 * (t / 4));
                let noise = (i * 7919 + t * 104_729) % 251;
                let still = (x / 9 + y / 7) % 5 * 40;
                if (x / 24 + y / 24) % 6 == 0 { noise as u8 } else { (still + x % 11) as u8 }
            };
            (0..width * height).map(sample).collect()
        };
        let picture = |t: usize| Frame {
            pts: std::time::Duration::from_millis(40 * t as u64),
            width: 192,
            height: 144,
            planes: [plane(t, 192, 144), plane(t, 96, 72), plane(t + 1, 96, 72)],
            strides: [192, 96, 96],
            concealed_macroblocks: 0,
        };
        (0..9).map(picture).collect()
    }

    fn encode(threads: usize) -> Vec<u8> {
        let settings = H265Settings {
            rate: RateControl::Quality { number: 28.0, limit: None },
            effort: Effort::Fast,
            threads,
            ..H265Settings::default()
        };
        let mut encoder = H265Encoder::new(192, 144, (25, 1), settings).expect("encoder");
        let clip = clip();
        let mut packets = Vec::new();
        for frame in &clip {
            packets.extend(Encoder::encode(&mut encoder, frame).expect("encode"));
        }
        packets.extend(encoder.flush().expect("flush"));
        assert_eq!(packets.len(), clip.len());
        packets.iter().flat_map(|packet| packet.data.to_vec()).collect()
    }

    #[test]
    fn it_does_not_matter_which_thread_is_late() {
        let alone = encode(1);
        for every in [2, 30, 200] {
            STUMBLES.store(every, std::sync::atomic::Ordering::Relaxed);
            for threads in [2, 3, 7] {
                assert!(encode(threads) == alone, "{threads} threads, sleeping one time in {every}");
            }
        }
        STUMBLES.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}
