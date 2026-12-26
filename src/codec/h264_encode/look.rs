//! Looking at pictures before they are coded: where the texture of one is, see
//! [`super::adaptive`], and how much it differs from another, see
//! [`super::scene`] and [`super::fade`].
//!
//! Every picture and every comparison is a job for the threads of a [`crew`].
//! They do it while others code earlier pictures, so that the thread that
//! calls the encoder only has to wait when it is far ahead of them. Each row of
//! macroblocks is looked at on its own.
//!
//! [`crew`]: super::crew

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::adaptive::{measure_row, Texture};
use super::crew::{Desk, Mishap, Piece, Work};
use super::fade::{Fade, Shade};
use super::planes::Picture;
use super::scene::{Small, SmallRow, Sums};

/// A small copy that somebody is making.
pub(super) type Promised = Arc<OnceLock<Arc<Small>>>;

/// Rows that any thread may take, from the top.
#[derive(Debug, Default)]
struct Rows {
    next: AtomicUsize,
    done: AtomicUsize,
}

impl Rows {
    fn are_left(&self, count: usize) -> bool {
        self.next.load(Ordering::Relaxed) < count
    }

    /// Does what is left. Returns true to the one thread that finishes the last
    /// row.
    fn work(&self, count: usize, mut row: impl FnMut(usize)) -> bool {
        let mut last = false;
        loop {
            let y = self.next.fetch_add(1, Ordering::Relaxed);
            if y >= count {
                return last;
            }
            row(y);
            last = self.done.fetch_add(1, Ordering::SeqCst) + 1 == count;
        }
    }
}

/// Makes the small copy of a picture, and measures its texture.
pub(super) struct Look {
    source: Arc<Picture>,
    texture: bool,
    rows: Rows,
    seen: Vec<OnceLock<(SmallRow, Vec<f32>)>>,
    small: Promised,
    desk: Arc<Desk>,
    mishap: Mishap,
}

impl Look {
    pub(super) fn new(source: Arc<Picture>, texture: bool, desk: Arc<Desk>) -> Self {
        let rows = source.luma.height / 16;
        Look {
            source,
            texture,
            rows: Rows::default(),
            seen: std::iter::repeat_with(OnceLock::new).take(rows).collect(),
            small: Promised::default(),
            desk,
            mishap: Mishap::default(),
        }
    }

    /// The small copy, to wait for.
    pub(super) fn small(&self) -> &Promised {
        &self.small
    }

    pub(super) fn is_done(&self) -> bool {
        self.small.get().is_some()
    }

    /// What came out, once it is done.
    pub(super) fn result(&self) -> (Arc<Small>, Option<Texture>) {
        self.mishap.pass_on();
        let small = Arc::clone(self.small.wait());
        let texture = || Texture::new(self.seen.iter().map(|row| row.wait().1.as_slice()));
        (small, self.texture.then(texture))
    }

    fn work(&self) {
        let last = self.rows.work(self.seen.len(), |y| {
            let look = || {
                let texture = if self.texture { measure_row(&self.source.luma, y) } else { Vec::new() };
                (Small::row(&self.source, y), texture)
            };
            // A bad row still has to be there, so that nobody waits for ever.
            let seen = self.mishap.guard(look).unwrap_or_else(|| {
                let width = self.source.luma.width;
                ((vec![0; width], [vec![0; width / 2], vec![0; width / 2]]), Vec::new())
            });
            let _ = self.seen[y].set(seen);
        });
        if last {
            let rows = self.seen.iter().map(|row| &row.wait().0);
            let _ = self.small.set(Arc::new(Small::new(rows, self.source.luma.width)));
            self.desk.tell_all();
        }
    }
}

impl Work for Look {
    fn take(self: Arc<Self>) -> Option<Piece> {
        self.has_piece().then(|| -> Piece { Box::new(move |_| self.work()) })
    }

    fn has_piece(&self) -> bool {
        self.rows.are_left(self.seen.len())
    }
}

/// Compares a picture with one shown before it, or only with itself if there
/// is none, and finds out whether it is a brighter or darker version of it.
pub(super) struct Compare {
    now: Promised,
    before: Option<Promised>,
    /// Whether to look for a fade.
    fades: bool,
    /// Rows of macroblocks.
    height: usize,
    /// First as the pictures are, and then as they would be with each kind of
    /// fade that is likely.
    passes: [Pass; 1 + Shade::KINDS],
    result: OnceLock<(Option<Fade>, Sums)>,
    desk: Arc<Desk>,
    mishap: Mishap,
}

#[derive(Default)]
struct Pass {
    /// What to compare with, once that is known: [`Compare::before`], or what a
    /// fade makes of it.
    before: OnceLock<(Option<Shade>, Arc<Small>)>,
    rows: Rows,
    sums: Mutex<Sums>,
}

impl Pass {
    fn sums(&self) -> Sums {
        *self.sums.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Compare {
    pub(super) fn new(
        now: &Promised,
        before: Option<&Promised>,
        height: usize,
        fades: bool,
        desk: Arc<Desk>,
    ) -> Self {
        Compare {
            now: Arc::clone(now),
            before: before.cloned(),
            fades,
            height,
            passes: Default::default(),
            result: OnceLock::new(),
            desk,
            mishap: Mishap::default(),
        }
    }

    pub(super) fn is_done(&self) -> bool {
        self.result.get().is_some()
    }

    /// What came out, once it is done: the fade, and the differences that
    /// remain with it.
    pub(super) fn result(&self) -> (Option<Fade>, Sums) {
        self.mishap.pass_on();
        *self.result.wait()
    }

    /// The pass that has rows to look at, with both pictures.
    fn open(&self) -> Option<(usize, &Arc<Small>)> {
        let now = self.now.get()?;
        if let (Some(before), None) = (&self.before, self.passes[0].before.get()) {
            let _ = self.passes[0].before.set((None, Arc::clone(before.get()?)));
        }
        // Only the last one can have any left.
        let last = match self.before {
            Some(_) => self.passes.iter().rposition(|pass| pass.before.get().is_some())?,
            None => 0,
        };
        self.passes[last].rows.are_left(self.height).then_some((last, now))
    }

    fn work(&self, index: usize, now: &Small) {
        let pass = &self.passes[index];
        let before = pass.before.get().map(|(_, before)| &**before);
        let last = pass.rows.work(self.height, |y| {
            let row = self.mishap.guard(|| Sums::of(now, y, before)).unwrap_or_default();
            pass.sums.lock().unwrap_or_else(PoisonError::into_inner).add(row);
        });
        if last {
            // Without a result nobody would stop waiting.
            let nothing = || Some((None, Sums::default()));
            if let Some(result) = self.mishap.guard(|| self.conclude(index, now)).unwrap_or_else(nothing) {
                let _ = self.result.set(result);
            }
            self.desk.tell_all();
        }
    }

    /// What follows from a finished pass. `None` if there is to be another one.
    fn conclude(&self, index: usize, now: &Small) -> Option<(Option<Fade>, Sums)> {
        let plain = self.passes[0].sums();
        let (true, Some((_, before))) = (self.fades, self.passes[0].before.get()) else {
            return Some((None, plain));
        };
        let sums = self.passes[index].sums();
        let shade = self.passes[index].before.get().and_then(|&(shade, _)| shade);
        if let Some(shade) = shade.filter(|_| Fade::is_worth_it(sums, plain)) {
            return Some((Fade::with(Some(shade), before, now), sums));
        }
        let next = self.passes.get(index + 1);
        let shade = Shade::likely(before, now).and_then(|kinds| kinds.get(index).copied());
        if let (Some(pass), Some(shade)) = (next, shade) {
            let _ = pass.before.set((Some(shade), Arc::new(shade.apply(before))));
            return None;
        }
        Some((Fade::with(None, before, now), plain))
    }
}

impl Work for Compare {
    fn take(self: Arc<Self>) -> Option<Piece> {
        let (index, now) = self.open()?;
        let now = Arc::clone(now);
        Some(Box::new(move |_| self.work(index, &now)))
    }

    fn has_piece(&self) -> bool {
        self.open().is_some()
    }
}
