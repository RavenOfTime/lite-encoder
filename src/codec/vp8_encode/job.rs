//! Coding a picture on several threads.
//!
//! A macroblock needs the ones to its left and above it to be decided, up to the
//! one above to the right, and nothing else of its picture. So as soon as the
//! first ones of a row are done, the row below can begin. Once all rows are
//! through, what is left is done in stages:
//!
//! 1. Filter levels are tried out on some rows, as often as it takes.
//! 2. The probabilities that the picture is written with are worked out, while
//!    another thread filters the picture.
//! 3. The coefficients are written, in as many parts as there are.
//!
//! No result depends on which thread is how fast.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::bits::BoolWriter;
use super::filter::{error_of, filter_of, lowest, planes, sample_rows, Filtering, Levels, Mark, Strip, APART};
use super::inter::{say_intra, Beside, Common, Decider, Outcome};
use super::macroblock::{
    block_mode_path, chroma_mode_path, put_coefficients, whole_mode_path, Around, Body, Choice, Coder, Intra,
    Quantizer, Samples, Side,
};
use super::places::{self, Uses, FILLED, INTRA, SEGMENTS};
use super::search::Ledger;
use super::syntax::{Header, State};
use super::tokens::{Counts, Decision, Probabilities};
use super::vectors::{Mode, Neighbour};
use crate::codec::encode_common::crew::{Crew, Desk, Locker, Mishap, Piece, Work};
use crate::codec::encode_common::plane::{Mv, Picture};
use crate::codec::vp8::header::FilterMode;
use crate::codec::vp8::loop_filter::FrameFilter;
use crate::codec::vp8::modes::BlockMode;
use crate::codec::vp8::tables::KEY_BLOCK_MODES;

/// All that a picture is coded from.
pub struct Task {
    pub header: Header,
    /// What a decoder has kept of the pictures before.
    pub state: State,
    /// In whole macroblocks.
    pub source: Arc<Picture>,
    pub common: Common,
    /// By segment.
    pub quantizers: [Quantizer; 4],
    /// The segments of the macroblocks, row by row, if there are any.
    pub segments: Option<Arc<Vec<u8>>>,
    /// The level of the loop filter in the header is no guess: rows are filtered as
    /// soon as they are there. Levels are only tried for the next picture.
    pub is_level_known: bool,
}

/// What a macroblock leaves to those below it and to its right.
#[derive(Clone, Copy)]
struct Edge {
    side: Side,
    neighbour: Neighbour,
    vectors: [Mv; 4],
}

impl Edge {
    fn outside(samples: u8) -> Self {
        Edge { side: Side::outside(samples), neighbour: Neighbour::default(), vectors: [Mv::ZERO; 4] }
    }
}

/// How often a thread looks for the row above before it lets others have the
/// processor in between.
const SPINS: usize = 200;

/// A row of macroblocks, on its way from left to right.
struct Going {
    left: Edge,
    /// The samples above and to the left, and what is known of that macroblock.
    corner: [u8; 3],
    before_above: Neighbour,
    strip: Strip,
    tokens: Vec<Decision>,
    modes: Vec<places::Decision>,
}

/// A row that is through.
struct Gone {
    strip: Strip,
    tokens: Vec<Decision>,
    modes: Vec<places::Decision>,
}

/// The place of a row, whatever its state.
struct Slot {
    gone: Mutex<Option<Gone>>,
    /// How many macroblocks are done, and what each of them left.
    done: AtomicUsize,
    below: Vec<OnceLock<Edge>>,
}

type Trials = Vec<(u8, Arc<Option<FrameFilter>>)>;

/// A piece of work, with its number among others like it.
enum Part {
    Row(usize),
    Trial(usize, Arc<Option<FrameFilter>>),
    First,
    Picture,
    Partition(usize),
}

/// What is to be done after the rows.
enum Stage {
    Rows,
    /// Trying these levels, on the sampled rows.
    Trial(Trials),
    /// The first part, the picture, and trials for the next one.
    Finish(Trials),
    Partitions,
    Over,
}

/// The pieces of a stage.
struct Progress {
    stage: Stage,
    next: usize,
    total: usize,
    done: usize,
}

/// A picture that is finished.
pub struct Coded {
    pub data: Vec<u8>,
    /// How long the first part is.
    pub first: usize,
    pub picture: Arc<Picture>,
    pub header: Header,
    /// The level of the loop filter that is best as far as is known, if any were
    /// tried.
    pub best_level: Option<u8>,
    /// What a decoder has now.
    pub state: State,
    /// The probabilities that every picture has of its own are of use for the next
    /// one like it.
    pub table: places::Table,
}

/// The rows once they are all through.
struct Rows {
    strips: Vec<Strip>,
    tokens: Vec<Vec<Decision>>,
    modes: Vec<Vec<places::Decision>>,
}

/// What the stages hand on.
#[derive(Default)]
struct Results {
    levels: Option<Levels>,
    trials: Vec<u64>,
    level: u8,
    best_level: Option<u8>,
    picture: Option<Arc<Picture>>,
    fitted: Option<Arc<(Probabilities, places::Table)>>,
    first: Vec<u8>,
    partitions: Vec<Vec<u8>>,
}

/// The coding of one picture.
pub struct Job {
    task: Task,
    /// In macroblocks.
    columns: usize,
    slots: Vec<Slot>,
    rows_left: AtomicUsize,
    uses: Mutex<(Counts, Uses)>,
    /// The picture as far as it is filtered, if that is done along with the rows.
    filtering: Mutex<Option<Filtering>>,
    rows: OnceLock<Rows>,
    progress: Mutex<Progress>,
    results: Mutex<Results>,
    over: AtomicBool,
    mishap: Mishap,
    desk: Arc<Desk>,
}

/// A panic is dealt with by [`Mishap`], so a lock that a panicking thread held is
/// as good as any other.
fn open<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a thread keeps between pieces.
#[derive(Default)]
struct Kept {
    band: [Vec<u8>; 3],
    ledgers: [Ledger; 4],
}

/// The macroblock at this place.
fn samples_at(picture: &Picture, (column, row): (usize, usize)) -> Samples {
    let mut samples: Samples = [[0; 16]; 24];
    let [luma, cb, cr] = planes(picture);
    for (y, line) in samples[..16].iter_mut().enumerate() {
        line.copy_from_slice(&luma.row(16 * row + y)[16 * column..][..16]);
    }
    for (y, line) in samples[16..].iter_mut().enumerate() {
        line[..8].copy_from_slice(&cb.row(8 * row + y)[8 * column..][..8]);
        line[8..].copy_from_slice(&cr.row(8 * row + y)[8 * column..][..8]);
    }
    samples
}

/// Says how a macroblock of a key picture is predicted, after those above and to the
/// left (11.2 to 11.4).
fn say_key(choice: &Choice, above: &[BlockMode; 4], left: &[BlockMode; 4], say: &mut impl FnMut(u16, bool)) {
    match choice.luma {
        Some(mode) => whole_mode_path(mode).iter().for_each(|&(bit, p)| say(p.into(), bit)),
        None => {
            say(145, false);
            let (mut above, mut left) = (*above, *left);
            for (i, &mode) in choice.blocks.iter().enumerate() {
                let (above, left) = (&mut above[i % 4], &mut left[i / 4]);
                let p = &KEY_BLOCK_MODES[*above as usize][*left as usize];
                block_mode_path(mode).iter().for_each(|&(bit, node)| say(p[usize::from(node)].into(), bit));
                (*above, *left) = (mode, mode);
            }
        }
    }
    chroma_mode_path(choice.chroma).iter().for_each(|&(bit, p)| say(p.into(), bit));
}

impl Job {
    pub fn new(task: Task, desk: &Arc<Desk>) -> Self {
        let (columns, rows) = task.common.size;
        let filtering = task.is_level_known.then(|| Filtering::new(task.common.size, filter_of(&task.header)));
        let slot = || Slot {
            gone: Mutex::default(),
            done: AtomicUsize::new(0),
            below: std::iter::repeat_with(OnceLock::new).take(columns).collect(),
        };
        Job {
            task,
            columns,
            slots: std::iter::repeat_with(slot).take(rows).collect(),
            rows_left: AtomicUsize::new(rows),
            uses: Mutex::default(),
            filtering: Mutex::new(filtering),
            rows: OnceLock::new(),
            progress: Mutex::new(Progress { stage: Stage::Rows, next: 0, total: rows, done: 0 }),
            results: Mutex::default(),
            over: AtomicBool::new(false),
            mishap: Mishap::default(),
            desk: Arc::clone(desk),
        }
    }

    /// Codes the picture with all threads there are.
    pub fn run(self, crew: &Crew, locker: &mut Locker) -> Coded {
        let job = Arc::new(self);
        crew.start(&job, false);
        // Otherwise one wakes the next, and that takes a while with many.
        job.desk.tell_all();
        crew.help_until(locker, || job.is_over());
        crew.drop_job(&job);
        job.mishap.pass_on();
        job.result()
    }

    fn is_over(&self) -> bool {
        self.over.load(Ordering::SeqCst)
    }

    /// What came of it, once it is over.
    fn result(&self) -> Coded {
        let results = std::mem::take(&mut *open(&self.results));
        let header = Header { level: results.level, ..self.task.header.clone() };
        let fitted = results.fitted.expect("made in the last stages");
        let (tokens, table) = &*fitted;
        Coded {
            data: header.frame(&results.first, &results.partitions),
            first: results.first.len(),
            best_level: results.best_level,
            picture: results.picture.expect("made in the last stages"),
            state: self.task.state.after(&header, tokens, table),
            table: table.clone(),
            header,
        }
    }

    /// Whether there is a piece to be handed out.
    fn has_next(&self, progress: &Progress) -> bool {
        let is_open = match progress.stage {
            Stage::Rows => {
                let finished = self.slots.len() - self.rows_left.load(Ordering::SeqCst);
                progress.next < finished + self.most_rows()
            }
            _ => true,
        };
        is_open && progress.next < progress.total && !self.is_over()
    }

    /// How many rows can be under way at the same time. Each is two macroblocks
    /// behind the one above, whose right end it needs.
    fn most_rows(&self) -> usize {
        self.columns.div_ceil(2)
    }

    /// Waits until the row above has `needed` macroblocks. Returns whether there is any
    /// use in going on.
    ///
    /// All threads go from row to row, one behind the other, so the wait is short, and
    /// there is nothing else to do. To sleep takes far longer: until a thread has been
    /// woken the ones behind it could have done several macroblocks each.
    fn wait_for_row(&self, above: &Slot, needed: usize) -> bool {
        let mut turns = 0;
        while above.done.load(Ordering::SeqCst) < needed {
            if self.is_over() {
                return false;
            }
            turns += 1;
            if turns < SPINS {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        true
    }

    fn code_row(&self, row: usize, kept: &mut Kept) {
        let planes = [256, 64, 64].map(|size| vec![0; size * self.columns]);
        let mut going = Going {
            left: Edge::outside(129),
            // Above the picture it is 127 in the corner too, to its left 129 (12.2).
            corner: if row == 0 { [127; 3] } else { [129; 3] },
            before_above: Neighbour::default(),
            strip: Strip { planes, marks: Vec::with_capacity(self.columns) },
            tokens: Vec::new(),
            modes: Vec::new(),
        };
        let slot = &self.slots[row];
        let above = row.checked_sub(1).map(|above| &self.slots[above]);
        for column in 0..self.columns {
            // The one above to the right has to be there, too.
            let needed = (column + 2).min(self.columns);
            if above.is_some_and(|above| !self.wait_for_row(above, needed)) {
                return;
            }
            let below = self.macroblock((column, row), &mut going, kept);
            // Only this row fills it.
            let _ = slot.below[column].set(below);
            slot.done.store(column + 1, Ordering::SeqCst);
        }
        self.end_row(slot, going);
    }

    fn macroblock(&self, at: (usize, usize), going: &mut Going, kept: &mut Kept) -> Edge {
        let (column, row) = at;
        let Going { left, corner, before_above, strip, tokens, modes } = going;
        let outside = Edge::outside(127);
        let edge_above = |column: usize| match row.checked_sub(1) {
            Some(above) => self.slots[above].below[column].get().expect("waited for"),
            None => &outside,
        };
        let above = edge_above(column);
        let beside = match (row, column + 1 < self.columns) {
            (0, _) => [127; 4],
            (_, true) => *edge_above(column + 1).side.luma.first_chunk().expect("four of 16"),
            (_, false) => [above.side.luma[15]; 4],
        };
        let around =
            Around { above: &above.side, left: &left.side, corner: *corner, beside, inside: (row > 0, column > 0) };
        let segment = self.task.segments.as_ref().map_or(0, |segments| segments[row * self.columns + column]);
        let quantizer = &self.task.quantizers[usize::from(segment)];
        let source = samples_at(&self.task.source, at);

        let common = &self.task.common;
        let mut below = *above;
        let mut right = *left;
        let mut say = |number: u16, bit: bool| modes.push(number << 1 | u16::from(bit));
        if self.task.header.has_map {
            say(SEGMENTS, segment > 1);
            say(SEGMENTS + 1 + u16::from(segment / 2), segment % 2 == 1);
        }
        let mut put = |body: &Body, say: &mut dyn FnMut(u16, bool)| {
            let is_filled = put_coefficients(body, tokens, &mut below.side, &mut right.side);
            say(FILLED, !is_filled);
            is_filled
        };
        let (samples, mark);
        if self.task.header.key.is_some() {
            let coder = Coder { quantizer, prices: &common.tokens, modes: &common.intra, tries: common.tries.key };
            let Intra { choice, body } = coder.intra(&source, &around, i64::MAX).expect("there is no limit");
            let is_filled = put(&body, &mut say);
            say_key(&choice, &above.side.modes, &left.side.modes, &mut say);
            below.side.modes = [12, 13, 14, 15].map(|i| choice.blocks[i]);
            right.side.modes = [3, 7, 11, 15].map(|i| choice.blocks[i]);
            mark = Mark { kind: kind_of(&choice), reference: 0, segment, is_filled };
            samples = body.samples;
        } else {
            let beside = Beside {
                around: [above.neighbour, left.neighbour, *before_above],
                above: &above.vectors,
                left: &left.vectors,
            };
            let decider = Decider::new(common, quantizer, at, &source, around, beside);
            let (neighbour, edges);
            match decider.decide(&mut kept.ledgers) {
                Outcome::Intra(choice, body) => {
                    let is_filled = put(&body, &mut say);
                    say(INTRA, false);
                    say_intra(&choice, &mut say);
                    (neighbour, edges) = (Neighbour::default(), [[Mv::ZERO; 4]; 2]);
                    mark = Mark { kind: kind_of(&choice), reference: 0, segment, is_filled };
                    samples = body.samples;
                }
                Outcome::Inter(way, body) => {
                    let is_filled = put(&body, &mut say);
                    decider.say(&way, &mut say);
                    let is_split = way.mode == Mode::Split;
                    neighbour = Neighbour { mv: way.vectors.last(), reference: way.reference, is_split };
                    edges = way.vectors.edges();
                    let kind = match way.mode {
                        Mode::Zero => FilterMode::Zero,
                        Mode::Split => FilterMode::Split,
                        _ => FilterMode::Vector,
                    };
                    mark = Mark { kind, reference: way.reference, segment, is_filled };
                    samples = body.samples;
                }
            }
            (below.neighbour, right.neighbour) = (neighbour, neighbour);
            [below.vectors, right.vectors] = edges;
        }
        below.side.take_lowest(&samples);
        right.side.take_rightmost(&samples);
        *corner = [above.side.luma[15], above.side.chroma[0][7], above.side.chroma[1][7]];
        *before_above = above.neighbour;
        *left = right;

        strip.marks.push(mark);
        let [luma, cb, cr] = &mut strip.planes;
        for (line, samples) in luma.chunks_exact_mut(16 * self.columns).zip(&samples[..16]) {
            line[16 * column..][..16].copy_from_slice(samples);
        }
        let lines = cb.chunks_exact_mut(8 * self.columns).zip(cr.chunks_exact_mut(8 * self.columns));
        for ((cb, cr), samples) in lines.zip(&samples[16..]) {
            cb[8 * column..][..8].copy_from_slice(&samples[..8]);
            cr[8 * column..][..8].copy_from_slice(&samples[8..]);
        }
        below
    }

    /// A row is through.
    fn end_row(&self, slot: &Slot, going: Going) {
        let Going { strip, tokens, modes, .. } = going;
        let (mut counts, mut uses) = (Counts::default(), Uses::default());
        counts.see(&tokens);
        uses.see(&modes);
        {
            let mut sum = open(&self.uses);
            sum.0.add(&counts);
            sum.1.add(&uses);
        }
        *open(&slot.gone) = Some(Gone { strip, tokens, modes });
        self.filter_rows();
        if self.rows_left.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.after_rows();
        }
        self.desk.tell();
    }

    /// Filters all rows that are there, unless another thread is at it.
    fn filter_rows(&self) {
        loop {
            let next = {
                let Ok(mut filtering) = self.filtering.try_lock() else { return };
                let Some(filtering) = filtering.as_mut() else { return };
                while let Some(slot) = self.slots.get(filtering.rows) {
                    let Some(gone) = &*open(&slot.gone) else { break };
                    filtering.add(&gone.strip);
                }
                filtering.rows
            };
            // Whoever brought one just before the lock was free has gone away again.
            if self.slots.get(next).is_none_or(|slot| open(&slot.gone).is_none()) {
                return;
            }
        }
    }

    fn after_rows(&self) {
        let filtering = open(&self.filtering).take();
        let mut rows = Rows { strips: Vec::new(), tokens: Vec::new(), modes: Vec::new() };
        for Gone { strip, tokens, modes } in self.slots.iter().filter_map(|slot| open(&slot.gone).take()) {
            rows.strips.push(strip);
            rows.tokens.push(tokens);
            rows.modes.push(modes);
        }
        let level = self.task.header.level;
        let tries = &self.task.common.tries;
        if let Some(mut filtering) = filtering {
            // The last ones, if the thread that was at it had no time for them.
            rows.strips.iter().skip(filtering.rows).for_each(|strip| filtering.add(strip));
            {
                let mut results = open(&self.results);
                results.level = level;
                results.picture = Some(Arc::new(filtering.finish()));
            }
            let _ = self.rows.set(rows);
            let around = [level.saturating_sub(APART), level, (level + APART).min(63)];
            return self.finish(if tries.is_echo { &[] } else { &around });
        }
        let _ = self.rows.set(rows);
        let (search, levels) = Levels::begin(level, tries.filter_step);
        open(&self.results).levels = Some(search);
        self.try_levels(levels);
    }

    /// Begins with a stage of so many pieces.
    fn enter(&self, stage: Stage, total: usize) {
        *open(&self.progress) = Progress { stage, next: 0, total, done: 0 };
        self.desk.tell();
    }

    fn sampled(&self) -> Vec<usize> {
        sample_rows(self.slots.len(), self.task.common.tries.filter_rows)
    }

    /// What it takes to try levels on the sampled rows, and the number of pieces.
    fn trials(&self, levels: &[u8]) -> (Trials, usize) {
        let total = levels.len() * self.sampled().len();
        open(&self.results).trials = vec![0; total];
        let filter = |level| filter_of(&Header { level, ..self.task.header.clone() });
        (levels.iter().map(|&level| (level, Arc::new(filter(level)))).collect(), total)
    }

    /// Tries levels for the filter, or goes on if there are none to try.
    fn try_levels(&self, levels: Vec<u8>) {
        if levels.is_empty() {
            {
                let mut results = open(&self.results);
                results.level = results.levels.as_ref().map_or(0, Levels::best);
                results.best_level = Some(results.level);
            }
            return self.finish(&[]);
        }
        let (trials, total) = self.trials(&levels);
        self.enter(Stage::Trial(trials), total);
    }

    /// Writes all but the coefficients, and tries these levels for the next picture.
    fn finish(&self, levels: &[u8]) {
        let (trials, total) = self.trials(levels);
        self.enter(Stage::Finish(trials), 2 + total);
    }

    /// Does a piece of a stage, and goes on to the next stage after the last.
    fn do_part(&self, part: Part, kept: &mut Kept) {
        if let Part::Row(row) = part {
            return self.code_row(row, kept);
        }
        let rows = self.rows.get().expect("the first stage is over");
        match part {
            Part::Row(_) => {}
            Part::Trial(number, filter) => {
                let sampled = self.sampled();
                let row = sampled[number % sampled.len()];
                let error = error_of(&rows.strips, row, (*filter).as_ref(), &self.task.source, &mut kept.band);
                open(&self.results).trials[number] = error;
            }
            Part::First => self.write_first(rows),
            Part::Picture => {
                let level = open(&self.results).level;
                if !self.task.is_level_known {
                    let filter = filter_of(&Header { level, ..self.task.header.clone() });
                    let mut filtering = Filtering::new(self.task.common.size, filter);
                    rows.strips.iter().for_each(|strip| filtering.add(strip));
                    open(&self.results).picture = Some(Arc::new(filtering.finish()));
                }
            }
            Part::Partition(number) => {
                let fitted = open(&self.results).fitted.clone().expect("the stage before");
                let mut writer = BoolWriter::new();
                for tape in rows.tokens.iter().skip(number).step_by(1 << self.task.header.partitions) {
                    fitted.0.write_tape(tape, &mut writer);
                }
                open(&self.results).partitions[number] = writer.finish();
            }
        }
        let mut progress = open(&self.progress);
        progress.done += 1;
        if progress.done < progress.total {
            return;
        }
        let stage = std::mem::replace(&mut progress.stage, Stage::Over);
        drop(progress);
        match stage {
            Stage::Trial(trials) => {
                let mut results = open(&self.results);
                let errors = self.errors(&trials, &results.trials);
                let search = results.levels.as_mut().expect("begun before");
                let levels = search.next(errors.into_iter());
                drop(results);
                self.try_levels(levels);
            }
            Stage::Finish(trials) => {
                let count = 1 << self.task.header.partitions;
                {
                    let mut results = open(&self.results);
                    let errors = self.errors(&trials, &results.trials);
                    if let Some(around) = errors.first_chunk() {
                        results.best_level = Some(lowest(*around));
                    }
                    results.partitions = vec![Vec::new(); count];
                }
                self.enter(Stage::Partitions, count);
            }
            _ => self.end(),
        }
    }

    /// The levels that were tried with their errors.
    fn errors(&self, trials: &Trials, errors: &[u64]) -> Vec<(u8, u64)> {
        let sums = errors.chunks(self.sampled().len().max(1)).map(|errors| errors.iter().sum());
        trials.iter().map(|&(level, _)| level).zip(sums).collect()
    }

    fn end(&self) {
        self.over.store(true, Ordering::SeqCst);
        self.desk.tell_all();
    }

    /// Works out the probabilities, and writes the first part with them.
    fn write_first(&self, rows: &Rows) {
        let (counts, uses) = &*open(&self.uses);
        let Task { state, header, .. } = &self.task;
        let level = open(&self.results).level;
        let (tokens, table) = (state.tokens.fitting(counts), state.table.fitting(uses));
        let mut bits = Header { level, ..header.clone() }.write(state, &tokens, &table);
        rows.modes.iter().for_each(|tape| table.write_tape(tape, &mut bits));
        let mut results = open(&self.results);
        results.first = bits.finish();
        results.fitted = Some(Arc::new((tokens, table)));
    }

    /// Runs a piece. If it panics the job is over.
    fn guarded(&self, piece: impl FnOnce()) {
        if self.mishap.guard(piece).is_none() {
            self.end();
        }
    }
}

fn kind_of(choice: &Choice) -> FilterMode {
    if choice.luma.is_some() { FilterMode::Whole } else { FilterMode::Blocks }
}

impl Work for Job {
    fn take(self: Arc<Self>) -> Option<Piece> {
        let mut progress = open(&self.progress);
        if !self.has_next(&progress) {
            return None;
        }
        let number = progress.next;
        progress.next += 1;
        let trial = |trials: &Trials, number: usize| {
            let (_, filter) = &trials[number / self.sampled().len()];
            Part::Trial(number, Arc::clone(filter))
        };
        let part = match (&progress.stage, number) {
            (Stage::Rows, _) => Part::Row(number),
            (Stage::Trial(trials), _) => trial(trials, number),
            (Stage::Finish(_), 0) => Part::First,
            (Stage::Finish(_), 1) => Part::Picture,
            (Stage::Finish(trials), _) => trial(trials, number - 2),
            (Stage::Partitions | Stage::Over, _) => Part::Partition(number),
        };
        drop(progress);
        Some(Box::new(move |locker| self.guarded(|| self.do_part(part, locker.get()))))
    }

    fn has_piece(&self) -> bool {
        self.has_next(&open(&self.progress))
    }
}
