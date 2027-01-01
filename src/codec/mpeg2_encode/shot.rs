//! Coding one picture, with several threads if there are any.
//!
//! The picture is cut into bands of a few rows, always in the same way. A thread
//! takes a band and makes the slices of it. Nothing in there needs another band.
//! So the stream is the same for any number of threads.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::headers::Opening;
use super::row::{Band, Coder, RuleBook, Tools};
use super::search::Vector;
use crate::codec::encode_common::crew::{Desk, Mishap, Piece, Work};
use crate::codec::encode_common::plane::Picture;

/// Rows of macroblocks in a band. The first of them only guesses what the
/// vectors above it are.
const ROWS: usize = 2;

/// A picture that others are predicted from.
pub struct Anchor {
    pub picture: Picture,
    pub motion: Vec<Vector>,
}

/// Bands of finished pictures. Using their memory again saves the time for
/// getting new.
pub type Shelf = Arc<Mutex<Vec<Band>>>;

/// Everything about a picture that is known before it is coded.
pub struct Plan {
    pub source: Arc<Picture>,
    pub opening: Opening,
    pub tools: Tools,
    pub rules: Arc<RuleBook>,
    /// The code of the scale of each macroblock, or nothing if all have the same.
    pub codes: Vec<u8>,
    pub before: Option<Arc<Anchor>>,
    pub after: Option<Arc<Anchor>>,
    /// How long after the first of these it is, and how long the second one is
    /// after the first.
    pub times: [i32; 2],
    /// Whether it matters what a decoder makes of it.
    pub keeps_samples: bool,
}

/// A picture on its way through the encoder.
pub struct Shot {
    pub source: Arc<Picture>,
    /// In macroblocks.
    pub size: (usize, usize),
    pub opening: Opening,
    pub tools: Tools,
    pub rules: Arc<RuleBook>,
    /// The code of the scale of each macroblock, or nothing if all have the same.
    pub codes: Vec<u8>,
    pub before: Option<Arc<Anchor>>,
    pub after: Option<Arc<Anchor>>,
    pub times: [i32; 2],
    pub keeps_samples: bool,
    bands: Vec<OnceLock<Band>>,
    /// The next band to be coded.
    next: AtomicUsize,
    left: AtomicUsize,
    desk: Arc<Desk>,
    shelf: Shelf,
    mishap: Mishap,
}

impl Shot {
    pub fn new(plan: Plan, desk: Arc<Desk>, shelf: Shelf) -> Self {
        let Plan { source, opening, tools, rules, codes, before, after, times, keeps_samples } = plan;
        let size = (source.luma.width / 16, source.luma.height / 16);
        let count = size.1.div_ceil(ROWS);
        Self {
            source,
            size,
            opening,
            tools,
            rules,
            codes,
            before,
            after,
            times,
            keeps_samples,
            bands: std::iter::repeat_with(OnceLock::new).take(count).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(count),
            desk,
            shelf,
            mishap: Mishap::default(),
        }
    }

    fn rows(&self, index: usize) -> Range<usize> {
        ROWS * index..(ROWS * (index + 1)).min(self.size.1)
    }

    pub fn is_done(&self) -> bool {
        self.left.load(Ordering::Acquire) == 0
    }

    fn code_band(&self, index: usize) {
        let old = self.shelf.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        // Without a band nobody would stop waiting.
        let band = self.mishap.guard(|| Coder::code(self, self.rows(index), old)).unwrap_or_default();
        let _ = self.bands[index].set(band);
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.desk.tell_all();
        }
    }

    fn done_bands(&self) -> impl Iterator<Item = &Band> {
        self.bands.iter().filter_map(OnceLock::get)
    }

    /// How many bytes the slices have.
    pub fn length(&self) -> usize {
        self.done_bands().map(|band| band.bytes.len()).sum()
    }

    /// Adds the slices to what comes before them.
    pub fn finish(&self, out: &mut Vec<u8>) {
        self.mishap.pass_on();
        out.reserve(self.length());
        for band in self.done_bands() {
            out.extend_from_slice(&band.bytes);
        }
    }

    /// Copies the picture as a decoder has it.
    pub fn put_together(&self, out: &mut Picture) {
        let [cb, cr] = &mut out.chroma;
        for (i, plane) in [&mut out.luma, cb, cr].into_iter().enumerate() {
            let lines = self.done_bands().flat_map(|band| band.planes[i].chunks_exact(plane.width));
            for (y, line) in lines.enumerate() {
                let at = plane.offset(0, y as i32);
                plane.samples[at..at + plane.width].copy_from_slice(line);
            }
        }
    }

    /// Whether the picture has little to do with the one before.
    pub fn is_cut(&self) -> bool {
        let count: usize = self.done_bands().map(|band| band.intra).sum();
        5 * count > 3 * self.size.0 * self.size.1
    }

    /// The vectors of the picture, some rows at a time.
    pub fn motion(&self) -> impl Iterator<Item = &[Vector]> {
        self.done_bands().map(Band::motion)
    }
}

impl Drop for Shot {
    fn drop(&mut self) {
        let bands = self.bands.drain(..).filter_map(OnceLock::into_inner);
        self.shelf.lock().unwrap_or_else(PoisonError::into_inner).extend(bands);
    }
}

impl Work for Shot {
    fn take(self: Arc<Self>) -> Option<Piece> {
        // Only one thread at a time asks, so nothing can come in between.
        let index = self.next.load(Ordering::Relaxed);
        if index >= self.bands.len() {
            return None;
        }
        self.next.store(index + 1, Ordering::Relaxed);
        Some(Box::new(move |_| self.code_band(index)))
    }

    fn has_piece(&self) -> bool {
        self.next.load(Ordering::Relaxed) < self.bands.len()
    }
}
