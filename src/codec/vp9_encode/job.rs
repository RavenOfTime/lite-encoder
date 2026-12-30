//! Coding a picture on several threads.
//!
//! A superblock needs the ones to its left and above it to be decided, and
//! nothing else of its picture. So as soon as the first superblocks of a row are
//! done, the row below can begin, and each tile column goes on for itself. Once
//! all rows are through, what is left is done in stages:
//!
//! 1. Filter levels are tried out on some rows, as often as it takes.
//! 2. The probabilities that the picture is written with are worked out, while
//!    another thread filters the picture.
//! 3. The tiles are written, and the samples between those of the picture are
//!    worked out if others are predicted from it.
//!
//! No result depends on which thread is how fast.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::bits::BoolWriter;
use super::decide::{Bench, Coder, Task, Window, STRIDE};
use super::filter::{sample_rows, Levels, Rows, Strip};
use super::headers;
use super::interp::{half_plane, Halves};
use super::places::{Row, Uses};
use super::search::Reference;
use super::segments::tree_probs;
use super::syntax::{counts, Around, Scribe, Unsaid};
use crate::codec::encode_common::crew::{Crew, Desk, Locker, Mishap, Piece, Work};
use crate::codec::encode_common::plane::{Picture, Plane};
use crate::codec::vp9::header::{FrameHeader, TX_MODE_SELECT};
use crate::codec::vp9::mode_info::{BlockInfo, BlockMvs};
use crate::codec::vp9::modes::ModeRow;
use crate::codec::vp9::parse::tile_column;
use crate::codec::vp9::probs::{adapt_coef_probs, adapt_noncoef_probs, coef_update_factor, ProbContext};
use crate::codec::vp9::tables::SWITCHABLE;

/// What a superblock leaves to the one below it.
struct Below {
    blocks: Vec<(BlockInfo, BlockMvs, [u16; 2])>,
    around: Around,
    lines: [[u8; 64]; 3],
}

/// A row of superblocks in a tile column, on its way from left to right.
struct Going {
    here: ModeRow,
    above: ModeRow,
    window: Window,
    around: Around,
    strip: Strip,
    tape: Vec<u16>,
    unsaid: Unsaid,
}

/// A row that is through.
struct Gone {
    modes: ModeRow,
    strip: Strip,
    tape: Vec<u16>,
}

/// The place of a row, whatever its state.
struct Slot {
    /// `None` before it has begun, while a thread is at it, and afterwards.
    going: Mutex<Option<Box<Going>>>,
    gone: Mutex<Option<Gone>>,
    busy: AtomicBool,
    /// How many superblocks are done, and what each of them left.
    done: AtomicUsize,
    below: Vec<OnceLock<Below>>,
}

/// What is to be done after the rows.
enum Stage {
    Rows,
    /// Trying these levels, on the sampled rows.
    Trial(Vec<u8>),
    Finish,
    Tiles,
    Over,
}

/// The pieces of a stage. Rows of superblocks are counted elsewhere.
struct Progress {
    stage: Stage,
    next: usize,
    total: usize,
    done: usize,
}

/// A picture that is finished.
pub(super) struct Coded {
    pub(super) data: Vec<u8>,
    pub(super) reference: Arc<Reference>,
    pub(super) modes: Vec<Vec<ModeRow>>,
    pub(super) header: FrameHeader,
    /// The probabilities for the slot that this picture saves to.
    pub(super) saved: ProbContext,
}

/// What the stages hand on.
#[derive(Default)]
struct Results {
    levels: Option<Levels>,
    trials: Vec<u64>,
    header: Option<FrameHeader>,
    picture: Option<Arc<Picture>>,
    halves: [Option<Plane>; 3],
    probabilities: Option<Arc<Row>>,
    saved: Option<ProbContext>,
    compressed: Vec<u8>,
    tiles: Vec<Vec<u8>>,
}

/// The coding of one picture.
pub(super) struct Job {
    task: Task,
    /// The probabilities it begins with, and whether the picture before it was
    /// a key picture: both count when they are adapted.
    probs: ProbContext,
    after_key: bool,
    /// Where each tile column begins and ends.
    columns: Vec<(usize, usize)>,
    /// Row by row, the tile columns in each from left to right.
    slots: Vec<Slot>,
    rows_left: AtomicUsize,
    uses: Mutex<(Uses, Unsaid)>,
    rows: OnceLock<Rows>,
    tapes: OnceLock<Vec<Vec<u16>>>,
    progress: Mutex<Progress>,
    results: Mutex<Results>,
    over: AtomicBool,
    pub(super) mishap: Mishap,
    desk: Arc<Desk>,
}

/// A panic is dealt with by [`Mishap`], so a lock that a panicking thread held
/// is as good as any other.
fn open<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a thread keeps between pieces.
#[derive(Default)]
struct Kept {
    bench: Bench,
    uses: Option<Uses>,
    band: [Vec<u8>; 3],
}

impl Job {
    pub(super) fn new(task: Task, probs: ProbContext, after_key: bool, desk: &Arc<Desk>) -> Self {
        let header = &task.rules.header;
        let columns: Vec<_> = (0..1 << header.tile_cols_log2).map(|index| tile_column(header, index)).collect();
        let rows = header.sb64_rows() as usize;
        let slot = |&(start, end): &(usize, usize)| Slot {
            going: Mutex::default(),
            gone: Mutex::default(),
            busy: AtomicBool::new(false),
            done: AtomicUsize::new(0),
            below: std::iter::repeat_with(OnceLock::new).take((end - start).div_ceil(8)).collect(),
        };
        let slots: Vec<_> = (0..rows).flat_map(|_| columns.iter().map(slot)).collect();
        Job {
            rows_left: AtomicUsize::new(slots.len()),
            task,
            probs,
            after_key,
            columns,
            slots,
            uses: Mutex::new((Uses::new(), Unsaid::default())),
            rows: OnceLock::new(),
            tapes: OnceLock::new(),
            progress: Mutex::new(Progress { stage: Stage::Rows, next: 0, total: 0, done: 0 }),
            results: Mutex::default(),
            over: AtomicBool::new(false),
            mishap: Mishap::default(),
            desk: Arc::clone(desk),
        }
    }

    /// Codes the picture with all threads there are.
    pub(super) fn run(self, crew: &Crew, locker: &mut Locker) -> Coded {
        let job = Arc::new(self);
        crew.start(&job, false);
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
        let header = results.header.expect("made in the last stages");
        let mut data = headers::uncompressed(&header);
        data.extend_from_slice(&results.compressed);
        let count = results.tiles.len();
        for (i, tile) in results.tiles.into_iter().enumerate() {
            if i + 1 < count {
                data.extend_from_slice(&(tile.len() as u32).to_be_bytes());
            }
            data.extend_from_slice(&tile);
        }
        Coded {
            data,
            reference: Arc::new(Reference {
                picture: results.picture.expect("made in the last stages"),
                halves: Halves(results.halves.map(|plane| plane.unwrap_or_else(|| Plane::new(0, 0, 0)))),
            }),
            modes: self.rows.get().map(|rows| rows.modes.clone()).unwrap_or_default(),
            saved: results.saved.expect("made in the last stages"),
            header,
        }
    }

    /// Whether the next superblock of a row can be coded.
    fn is_ready(&self, index: usize) -> bool {
        let done = self.slots[index].done.load(Ordering::SeqCst);
        done < self.slots[index].below.len()
            && index
                .checked_sub(self.columns.len())
                .is_none_or(|above| self.slots[above].done.load(Ordering::SeqCst) > done)
    }

    fn find_row(&self) -> Option<usize> {
        (0..self.slots.len()).find(|&i| !self.slots[i].busy.load(Ordering::SeqCst) && self.is_ready(i))
    }

    fn begin_row(&self, index: usize) -> Box<Going> {
        let (row, tile) = (index / self.columns.len() * 8, index % self.columns.len());
        let (start, end) = self.columns[tile];
        let rules = &self.task.rules;
        let mut going = Box::new(Going {
            here: ModeRow::default(),
            above: ModeRow::default(),
            window: Window::default(),
            around: Around::default(),
            strip: Strip::default(),
            tape: Vec::new(),
            unsaid: Unsaid::default(),
        });
        going.here.begin(row, start, (rules.mi_rows - row).min(8), end - start);
        if row > 0 {
            going.above.begin(row - 8, start, 8, end - start);
        }
        let wide = (end - start).div_ceil(8);
        going.strip.strides = [64 * wide, 32 * wide, 32 * wide];
        for (plane, (samples, stride)) in going.strip.planes.iter_mut().zip(going.strip.strides).enumerate() {
            samples.resize(stride * (64 >> usize::from(plane > 0)), 0);
        }
        going
    }

    /// Goes on with a row as far as it can.
    fn code_row(&self, index: usize, kept: &mut Kept) {
        let slot = &self.slots[index];
        let mut going = open(&slot.going).take().unwrap_or_else(|| self.begin_row(index));
        while self.is_ready(index) {
            let at = slot.done.load(Ordering::SeqCst);
            let below = self.superblock(index, at, &mut going, &mut kept.bench);
            let _ = slot.below[at].set(below);
            if at + 1 == slot.below.len() {
                self.end_row(slot, *going, kept);
                return;
            }
            slot.done.store(at + 1, Ordering::SeqCst);
            self.desk.tell();
        }
        *open(&slot.going) = Some(going);
        slot.busy.store(false, Ordering::SeqCst);
        // The row above may have gone on just before.
        self.desk.tell();
    }

    fn superblock(&self, index: usize, at: usize, going: &mut Going, bench: &mut Bench) -> Below {
        let Going { here, above, window, around, strip, tape, unsaid } = going;
        let (row, col) = (here.row, here.col + 8 * at);
        around.above = Default::default();
        around.partition_above = [0; 8];
        std::mem::swap(&mut bench.window, window);
        bench.window.step_right();
        if row > 0 {
            let below = self.slots[index - self.columns.len()].below[at].get().expect("waited for");
            for &(info, mvs, [row, col]) in &below.blocks {
                above.store(row.into(), col.into(), info, mvs);
            }
            around.above = below.around.above;
            around.partition_above = below.around.partition_above;
            bench.window.set_above(&below.lines);
        }
        let above = (row > 0).then_some(&*above);
        let first = here.blocks.len();
        let prev = self.task.before.as_ref().map(|before| &before[row / 8][index % self.columns.len()]);
        let mut coder = Coder { task: &self.task, bench, here, above, prev, around: *around, segment: 0 };
        coder.superblock(row, col);
        let parts = &bench.parts;
        let mut scribe = Scribe {
            rules: &self.task.rules,
            tape,
            unsaid,
            around,
            here,
            above,
            ends: &parts.ends,
            levels: &parts.levels,
            notes: &parts.notes,
        };
        scribe.square(row, col, 3);
        debug_assert!(scribe.ends.is_empty() && scribe.levels.is_empty() && scribe.notes.is_empty());
        for (plane, (out, stride)) in strip.planes.iter_mut().zip(strip.strides).enumerate() {
            let size = 64 >> usize::from(plane > 0);
            let lines = bench.window.planes[plane][Window::offset(0, 0)..].chunks(STRIDE);
            for (out, line) in out.chunks_exact_mut(stride).zip(lines) {
                out[at * size..][..size].copy_from_slice(&line[..size]);
            }
        }
        let blocks = here.blocks[first..].iter().zip(&here.mvs[first..]).zip(&here.places[first..]);
        let below = Below {
            blocks: blocks.map(|((&info, &mvs), &place)| (info, mvs, place)).collect(),
            around: *around,
            lines: bench.window.last_lines(),
        };
        std::mem::swap(&mut bench.window, window);
        below
    }

    /// A row is through.
    fn end_row(&self, slot: &Slot, going: Going, kept: &mut Kept) {
        let Going { here, strip, tape, unsaid, .. } = going;
        let uses = kept.uses.get_or_insert_with(Uses::new);
        uses.clear();
        for &symbol in &tape {
            uses.count(usize::from(symbol >> 1), usize::from(symbol & 1));
        }
        {
            let mut sum = open(&self.uses);
            sum.0.add(uses);
            sum.1.add(&unsaid);
        }
        *open(&slot.gone) = Some(Gone { modes: here, strip, tape });
        slot.done.fetch_add(1, Ordering::SeqCst);
        if self.rows_left.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.after_rows();
        }
        self.desk.tell();
    }

    fn after_rows(&self) {
        let tiles = self.columns.len();
        let mut rows = Rows { strips: Vec::new(), modes: Vec::new() };
        let mut tapes = Vec::with_capacity(self.slots.len());
        for slots in self.slots.chunks(tiles) {
            let gone: Vec<Gone> = slots.iter().filter_map(|slot| open(&slot.gone).take()).collect();
            let (mut strips, mut modes) = (Vec::new(), Vec::new());
            for gone in gone {
                strips.push(gone.strip);
                modes.push(gone.modes);
                tapes.push(gone.tape);
            }
            rows.strips.push(strips);
            rows.modes.push(modes);
        }
        let _ = self.rows.set(rows);
        let _ = self.tapes.set(tapes);
        let guess = self.task.rules.header.loop_filter.level;
        let (search, levels) = Levels::begin(guess, self.task.tries.filter_step);
        open(&self.results).levels = Some(search);
        self.try_levels(levels);
    }

    /// Begins with a stage of so many pieces.
    fn enter(&self, stage: Stage, total: usize) {
        *open(&self.progress) = Progress { stage, next: 0, total, done: 0 };
        self.desk.tell();
    }

    fn sampled(&self) -> Vec<usize> {
        sample_rows(self.slots.len() / self.columns.len(), self.task.tries.filter_rows)
    }

    /// Tries levels for the filter, or goes on if there are none to try.
    fn try_levels(&self, levels: Vec<u8>) {
        let mut results = open(&self.results);
        if levels.is_empty() || self.task.tries.filter_step == 0 {
            let mut header = self.task.rules.header.clone();
            if self.task.tries.filter_step > 0 {
                header.loop_filter.level = results.levels.as_ref().map_or(0, Levels::best);
            }
            results.header = Some(header);
            drop(results);
            return self.enter(Stage::Finish, 2);
        }
        let total = levels.len() * self.sampled().len();
        results.trials = vec![0; total];
        drop(results);
        self.enter(Stage::Trial(levels), total);
    }

    /// Does a piece of a stage, and goes on to the next stage after the last.
    fn stage_piece(&self, number: usize, level: Option<u8>, kept: &mut Kept) {
        let is = |wanted: fn(&Stage) -> bool| wanted(&open(&self.progress).stage);
        if let Some(level) = level {
            let sampled = self.sampled();
            let rows = self.rows.get().expect("the first stage is over");
            let row = sampled[number % sampled.len()];
            let error = rows.error_at(&self.task.rules.header, level, row, &self.task.source, &mut kept.band);
            open(&self.results).trials[number] = error;
        } else if is(|stage| matches!(stage, Stage::Finish)) {
            if number == 0 {
                self.work_out_probabilities();
            } else {
                let header = open(&self.results).header.clone().expect("chosen before");
                let picture = self.rows.get().expect("the first stage is over").filter(&header);
                open(&self.results).picture = Some(Arc::new(picture));
            }
        } else if let Some(which) = number.checked_sub(self.columns.len()) {
            let picture = open(&self.results).picture.clone().expect("the stage before");
            let plane = half_plane(&picture.luma, which);
            open(&self.results).halves[which] = Some(plane);
        } else {
            let row = open(&self.results).probabilities.clone().expect("the stage before");
            let mut writer = BoolWriter::new();
            let tapes = self.tapes.get().expect("the first stage is over");
            for tape in tapes.iter().skip(number).step_by(self.columns.len()) {
                writer.replay(tape, &row);
            }
            open(&self.results).tiles[number] = writer.finish();
        }
        let mut progress = open(&self.progress);
        progress.done += 1;
        if progress.done < progress.total {
            return;
        }
        let stage = std::mem::replace(&mut progress.stage, Stage::Over);
        drop(progress);
        match stage {
            Stage::Trial(levels) => {
                let count = self.sampled().len();
                let mut results = open(&self.results);
                let sums: Vec<u64> = results.trials.chunks(count).map(|errors| errors.iter().sum()).collect();
                let search = results.levels.as_mut().expect("begun before");
                let levels = search.next(levels.into_iter().zip(sums));
                drop(results);
                self.try_levels(levels);
            }
            Stage::Finish => {
                open(&self.results).tiles = vec![Vec::new(); self.columns.len()];
                let is_reference = self.task.rules.header.refresh_frame_flags != 0;
                self.enter(Stage::Tiles, self.columns.len() + if is_reference { 3 } else { 0 });
            }
            _ => self.end(),
        }
    }

    fn end(&self) {
        self.over.store(true, Ordering::SeqCst);
        self.desk.tell_all();
    }

    /// What the picture is written with, and what is kept for later ones.
    fn work_out_probabilities(&self) {
        let (uses, unsaid) = &*open(&self.uses);
        let rules = &self.task.rules;
        let header = &rules.header;
        let mut probs = self.probs.clone();
        let compressed = headers::compressed(header, rules.says, &mut probs, uses);
        let mut segmentation = header.segmentation.clone();
        if segmentation.enabled && segmentation.update_map {
            segmentation.tree_probs = tree_probs(uses);
        }
        let row = Row::new(&probs, &segmentation);
        let saved = if header.error_resilient_mode || header.frame_parallel_decoding_mode {
            probs
        } else {
            let counts = counts(uses, unsaid);
            let mut after = probs;
            after.load_probs(&self.probs);
            let factor = coef_update_factor(header.frame_is_intra(), self.after_key);
            adapt_coef_probs(&mut after.coef, &self.probs.coef, &counts, factor);
            if !header.frame_is_intra() {
                after.load_probs2(&self.probs);
                let switchable = header.interpolation_filter == SWITCHABLE;
                let select = rules.says.tx_mode == TX_MODE_SELECT;
                adapt_noncoef_probs(&mut after, &counts, switchable, select, header.allow_high_precision_mv);
            }
            after
        };
        let mut results = open(&self.results);
        if let Some(header) = &mut results.header {
            header.header_size_in_bytes = compressed.len() as u16;
            header.segmentation = segmentation;
        }
        results.compressed = compressed;
        results.probabilities = Some(Arc::new(row));
        results.saved = Some(saved);
    }

    /// Runs a piece. If it panics the job is over.
    fn guarded(&self, piece: impl FnOnce()) {
        if self.mishap.guard(piece).is_none() {
            self.end();
        }
    }
}

impl Work for Job {
    fn take(self: Arc<Self>) -> Option<Piece> {
        if self.is_over() {
            return None;
        }
        let mut progress = open(&self.progress);
        if let Stage::Rows = progress.stage {
            let index = self.find_row()?;
            self.slots[index].busy.store(true, Ordering::SeqCst);
            drop(progress);
            return Some(Box::new(move |locker| self.guarded(|| self.code_row(index, locker.get()))));
        }
        if progress.next >= progress.total {
            return None;
        }
        let number = progress.next;
        progress.next += 1;
        let level = match &progress.stage {
            Stage::Trial(levels) => Some(levels[number / (progress.total / levels.len())]),
            _ => None,
        };
        drop(progress);
        Some(Box::new(move |locker| self.guarded(|| self.stage_piece(number, level, locker.get()))))
    }

    fn has_piece(&self) -> bool {
        if self.is_over() {
            return false;
        }
        let progress = open(&self.progress);
        match progress.stage {
            Stage::Rows => self.find_row().is_some(),
            _ => progress.next < progress.total,
        }
    }
}
