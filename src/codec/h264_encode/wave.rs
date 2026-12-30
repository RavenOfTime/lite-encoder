//! Coding pictures with several threads.
//!
//! Three things go on at once. Rows of macroblocks are coded like a wave:
//! each row stays a little behind the one above, whose macroblocks it
//! predicts from (the published idea is that of van der Tol, Jaspers and
//! Gelderblom, "Mapping of H.264 decoding on a multiprocessor architecture",
//! 2003). Behind the wave one thread at a time writes finished rows into the
//! stream, and one deblocks them and makes them ready to predict from. As soon
//! as enough of those are ready, the wave of the next picture can begin.
//!
//! A row that has to wait does not keep a thread: it is put aside, and the
//! thread looks for something else, in this picture or in the next one. Any
//! thread can go on with the row later.
//!
//! None of it depends on who does what when, so the stream is the same for any
//! number of threads. With one thread each row is coded, written and deblocked
//! before the next.
//!
//! # Why this cannot deadlock
//!
//! Nobody waits in the middle of a piece of work. While a picture is not done,
//! there is something in it that can be done, or somebody is at it: the topmost
//! row that is not finished needs nothing but finished ones, and those of the
//! picture before. A panic does not change that: [`Mishap`] catches it, and
//! the row is filled up.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::arith::Contexts;
use super::cells::Cells;
use super::crew::{stumble, Desk, Mishap, Piece, Work};
use super::deblock::deblock_row;
use super::decide::{line_of, Begun, BitPrice, Inputs, Mode, Row, RowCoder, Rules, Scratch, Tools};
use super::fade::Weights;
use super::guide::Guide;
use super::macroblock::{Kind, PictureType};
use super::planes::{Canvas, Lens, Picture, Plane, Reference};
use super::residual::ResidualCoder;
use super::slice::{SliceWriter, Tape};
use super::Statistics;
use crate::codec::frame_threads::Stash;
use crate::codec::h264::deblock::Thresholds;

/// What stays the same from picture to picture.
pub(super) struct Common {
    pub(super) tools: Tools,
    pub(super) rules: Rules,
    /// Both by luma quantizer, for I and P pictures and then for B pictures.
    pub(super) residual: [Vec<ResidualCoder>; 2],
    pub(super) prices: [Vec<BitPrice>; 2],
    /// To use again.
    pub(super) tapes: Stash<Tape>,
    pub(super) strips: Stash<Picture>,
}

/// What a picture is made of.
pub(super) struct Ingredients {
    pub(super) source: Arc<Picture>,
    pub(super) picture: PictureType,
    /// Both lists of reference pictures, the nearest first.
    pub(super) references: [Vec<Cited>; 2],
    pub(super) guides: [Option<Arc<Guide>>; 2],
    /// What becomes of this picture, if another one may be predicted from it.
    pub(super) target: Option<Arc<Reference>>,
    /// The macroblocks to fill, and those of a reference picture, see
    /// [`Inputs::earlier`].
    pub(super) cells: Arc<Cells>,
    pub(super) earlier: Option<Arc<Cells>>,
    /// The quantizer of each macroblock.
    pub(super) quantizers: Vec<u8>,
    /// The quantizer in the slice header, and the contexts to begin with.
    pub(super) qp: u8,
    pub(super) contexts: Option<Contexts>,
    pub(super) mode: Mode,
    /// See [`Inputs::most_bits`].
    pub(super) most_bits: u32,
}

/// A picture in a list of reference pictures, see [`Lens`].
pub(super) struct Cited {
    pub(super) picture: Arc<Reference>,
    pub(super) weights: Weights,
    pub(super) distance: i32,
}

impl Cited {
    fn lens(&self) -> Lens<'_> {
        Lens { picture: &self.picture, weights: self.weights, distance: self.distance }
    }
}

/// One attempt at a picture.
pub(super) struct Wave {
    common: Arc<Common>,
    from: Ingredients,
    desk: Arc<Desk>,
    progress: Mutex<Progress>,
    writer: Mutex<Option<SliceWriter>>,
    finisher: Mutex<Finisher>,
    done: AtomicBool,
    mishap: Mishap,
}

/// What has been done.
struct Progress {
    /// The next row to begin.
    next: usize,
    /// Rows that had to wait, from the top.
    aside: Vec<Begun>,
    /// Rows that are coded, until they are written or deblocked.
    tapes: Vec<Option<Tape>>,
    strips: Vec<Option<(Picture, End)>>,
    written: Line,
    finished: Line,
    statistics: Statistics,
}

/// Rows that have to be dealt with in order, by one thread at a time.
#[derive(Default)]
struct Line {
    done: usize,
    busy: bool,
}

/// See [`Row`].
#[derive(Clone, Copy)]
struct End {
    leading: usize,
    qp: Option<u8>,
}

/// What can be done next.
enum Task {
    /// The index in [`Progress::aside`].
    GoOn(usize),
    Begin,
    Write,
    Finish,
}

/// How many macroblocks a row goes on for before it looks whether a sleeping
/// thread could go on with the row below.
const TELL_EVERY: usize = 8;

/// Puts the rows of a picture together, deblocks them, and prepares the
/// picture to predict from.
struct Finisher {
    /// Taken out when the picture is done.
    canvas: Option<Canvas>,
    /// The quantizer of the last macroblock so far.
    qp: u8,
    /// Quantizers for deblocking, of the row above and of this one.
    quantizers: [Vec<u8>; 2],
    /// The sum of those that [`Row::leading`] macroblocks took over.
    taken_over: u64,
    thresholds: [Thresholds; 52],
}

/// What becomes of a picture.
pub(super) struct Outcome {
    pub(super) writer: SliceWriter,
    pub(super) canvas: Canvas,
    pub(super) statistics: Statistics,
}

impl Finisher {
    fn row(&mut self, y: usize, strip: &Picture, end: End, from: &Ingredients) {
        let cells = &*from.cells;
        let Some(canvas) = &mut self.canvas else { return };
        let picture = &mut canvas.picture;
        copy_row::<16>(&strip.luma, &mut picture.luma, y);
        for (from, to) in strip.chroma.iter().zip(&mut picture.chroma) {
            copy_row::<8>(from, to, y);
        }

        self.quantizers.swap(0, 1);
        let [above, here] = &mut self.quantizers;
        here.clear();
        let (width, height) = (picture.luma.width / 16, picture.luma.height / 16);
        for x in 0..width {
            let record = cells.record(x, y);
            let qp = if x < end.leading { self.qp } else { record.qp };
            here.push(if record.kind == Kind::Pcm { 0 } else { qp });
        }
        self.taken_over += end.leading as u64 * u64::from(self.qp);
        self.qp = end.qp.unwrap_or(self.qp);

        deblock_row(picture, y, |x, y| cells.record(x, y), [above, here], &self.thresholds);
        if let Some(target) = &from.target {
            // The next row still changes the lowest ones, three of luma and
            // one of chroma.
            let last = y + 1 == height;
            canvas.grow((y + 1) * 16 - if last { 0 } else { 4 });
            canvas.give(target);
        }
    }
}

/// Copies a row of macroblocks out of a strip. `N` is their size.
fn copy_row<const N: usize>(from: &Plane, to: &mut Plane, y: usize) {
    for r in 0..N {
        let row = from.row(line_of(y) * N + r);
        let start = to.offset(0, (y * N + r) as i32);
        to.samples[start..][..row.len()].copy_from_slice(row);
    }
}

impl Wave {
    /// `canvas` is the picture to fill.
    pub(super) fn new(
        common: Arc<Common>,
        from: Ingredients,
        writer: SliceWriter,
        mut canvas: Canvas,
        desk: Arc<Desk>,
    ) -> Self {
        canvas.start_over();
        let (width, height) = (from.source.luma.width / 16, from.source.luma.height / 16);
        let finisher = Finisher {
            canvas: Some(canvas),
            qp: from.qp,
            quantizers: [vec![0; width], vec![0; width]],
            taken_over: 0,
            thresholds: std::array::from_fn(|qp| Thresholds::new(qp as i32, 0, 0)),
        };
        let progress = Progress {
            next: 0,
            aside: Vec::new(),
            tapes: std::iter::repeat_with(|| None).take(height).collect(),
            strips: std::iter::repeat_with(|| None).take(height).collect(),
            written: Line::default(),
            finished: Line::default(),
            statistics: Statistics::default(),
        };
        Wave {
            common,
            from,
            desk,
            progress: Mutex::new(progress),
            writer: Mutex::new(Some(writer)),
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
        let mut finisher = open(&self.finisher);
        let mut statistics = open(&self.progress).statistics;
        statistics.quantizers += finisher.taken_over;
        Outcome {
            writer: open(&self.writer).take().expect("taken out only here"),
            canvas: finisher.canvas.take().expect("taken out only here"),
            statistics,
        }
    }

    /// The size in macroblocks.
    fn size(&self) -> (usize, usize) {
        let luma = &self.from.source.luma;
        (luma.width / 16, luma.height / 16)
    }

    fn coder<'a>(&'a self, lists: &'a [Vec<Lens<'a>>; 2], scratch: Scratch) -> RowCoder<'a> {
        let Ingredients { source, picture, cells, earlier, quantizers, qp, contexts, mode, most_bits, .. } =
            &self.from;
        let class = usize::from(*picture == PictureType::B);
        let inputs = Inputs {
            source,
            picture: *picture,
            references: lists.each_ref().map(Vec::as_slice),
            guides: self.from.guides.each_ref().map(Option::as_deref),
            cells,
            earlier: earlier.as_deref(),
            residual: &self.common.residual[class],
            prices: &self.common.prices[class],
            quantizers,
            qp: *qp,
            contexts: contexts.as_ref(),
            mode: *mode,
            most_bits: *most_bits,
        };
        RowCoder::new(inputs, self.common.tools, self.common.rules, scratch)
    }

    /// The most urgent thing that can be done now.
    fn choose(&self, now: &Progress) -> Option<Task> {
        // First what only one thread can do, as all the others may end up
        // waiting for it.
        if !now.finished.busy && now.strips.get(now.finished.done).is_some_and(Option::is_some) {
            return Some(Task::Finish);
        }
        if !now.written.busy && now.tapes.get(now.written.done).is_some_and(Option::is_some) {
            return Some(Task::Write);
        }
        let Ingredients { cells, references, .. } = &self.from;
        if let Some(i) = now.aside.iter().position(|begun| cells.serve_well(begun.x, begun.y)) {
            return Some(Task::GoOn(i));
        }
        let can_begin = now.next < now.tapes.len()
            && cells.serve_well(0, now.next)
            && references.iter().flatten().all(|cited| cited.picture.serves(now.next));
        can_begin.then_some(Task::Begin)
    }

    fn report(&self, change: impl FnOnce(&mut Progress)) {
        stumble();
        let mut progress = open(&self.progress);
        change(&mut progress);
        let height = progress.tapes.len();
        let done = progress.finished.done == height && progress.written.done == height;
        drop(progress);
        if done {
            self.done.store(true, Ordering::SeqCst);
            self.desk.tell_all();
        }
    }

    fn code(&self, mut begun: Begun, scratch: &mut Scratch) {
        let (width, y) = (self.size().0, begun.y);
        let lists = self.from.references.each_ref().map(|list| list.iter().map(Cited::lens).collect());
        let mut coder = self.coder(&lists, std::mem::take(scratch));
        let passed = |x: usize| {
            if x.is_multiple_of(TELL_EVERY) {
                self.desk.tell();
            }
        };
        let coded = self.mishap.guard(|| coder.code(&mut begun, passed));
        if coded.is_some() {
            *scratch = coder.into_scratch();
        } else {
            // Nobody knows what became of the row.
            begun.row = self.row();
            begun.x = width;
            self.from.cells.give_up(y);
        }
        self.report(|progress| {
            if begun.x < width {
                let at = progress.aside.partition_point(|other| other.y < y);
                progress.aside.insert(at, begun);
                return;
            }
            let row = begun.row;
            progress.tapes[y] = Some(row.tape);
            progress.strips[y] = Some((row.strip, End { leading: row.leading, qp: row.qp }));
            progress.statistics.add(&row.statistics);
        });
    }

    /// An empty row.
    fn row(&self) -> Row {
        Row {
            tape: self.common.tapes.take().unwrap_or_default(),
            strip: self.common.strips.take().unwrap_or_else(|| Row::strip(self.size().0)),
            leading: 0,
            qp: None,
            statistics: Statistics::default(),
        }
    }

    fn write(&self, y: usize, tape: Tape) {
        self.mishap.guard(|| {
            if let Some(writer) = &mut *open(&self.writer) {
                writer.play(&tape, y + 1 == self.size().1);
            }
        });
        self.common.tapes.put(tape);
        self.report(|progress| progress.written.advance());
    }

    fn finish(&self, y: usize, strip: Picture, end: End) {
        self.mishap.guard(|| open(&self.finisher).row(y, &strip, end, &self.from));
        self.common.strips.put(strip);
        self.report(|progress| progress.finished.advance());
    }
}

impl Work for Wave {
    fn take(self: Arc<Self>) -> Option<Piece> {
        let mut progress = open(&self.progress);
        let now = &mut *progress;
        let piece: Piece = match self.choose(now)? {
            Task::Finish => {
                let y = now.finished.done;
                let (strip, end) = now.strips[y].take()?;
                now.finished.busy = true;
                drop(progress);
                Box::new(move |_| self.finish(y, strip, end))
            }
            Task::Write => {
                let y = now.written.done;
                let tape = now.tapes[y].take()?;
                now.written.busy = true;
                drop(progress);
                Box::new(move |_| self.write(y, tape))
            }
            Task::GoOn(i) => {
                let begun = now.aside.remove(i);
                drop(progress);
                Box::new(move |locker| self.code(begun, locker.get()))
            }
            Task::Begin => {
                let y = now.next;
                now.next += 1;
                drop(progress);
                Box::new(move |locker| {
                    let begun = Begun::new(y, self.row());
                    self.code(begun, locker.get());
                })
            }
        };
        Some(piece)
    }

    fn has_piece(&self) -> bool {
        self.choose(&open(&self.progress)).is_some()
    }
}

impl Line {
    fn advance(&mut self) {
        (self.done, self.busy) = (self.done + 1, false);
    }
}

/// A panic is dealt with by [`Mishap`], so a lock that a panicking thread held
/// is as good as any other.
fn open<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::super::crew::shaky::STUMBLES;
    use super::super::{Effort, H264Encoder, H264Settings, RateControl};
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
        (0..7).map(picture).collect()
    }

    fn encode(threads: usize) -> Vec<u8> {
        let settings = H264Settings {
            rate: RateControl::Quality { number: 28.0, limit: None },
            effort: Effort::Fast,
            threads,
            ..H264Settings::default()
        };
        let mut encoder = H264Encoder::new(192, 144, (25, 1), settings).expect("encoder");
        // Several pictures under way at once, and then one at a time.
        let clip = clip();
        let (first, second) = clip.split_at(5);
        let mut packets = Vec::new();
        for frame in first {
            packets.extend(Encoder::encode(&mut encoder, frame).expect("encode"));
        }
        packets.extend(encoder.flush().expect("flush"));
        packets.extend(second.iter().map(|frame| encoder.encode(frame).expect("encode")));
        assert_eq!(packets.len(), clip.len());
        packets.iter().flat_map(|packet| packet.data.to_vec()).collect()
    }

    #[test]
    fn it_does_not_matter_which_thread_is_late() {
        let alone = encode(1);
        for every in [2, 30, 200] {
            STUMBLES.store(every, Ordering::Relaxed);
            for threads in [2, 3, 7] {
                assert!(encode(threads) == alone, "{threads} threads, sleeping one time in {every}");
            }
        }
        STUMBLES.store(0, Ordering::Relaxed);
    }
}
