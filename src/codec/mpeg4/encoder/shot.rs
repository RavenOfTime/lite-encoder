//! Coding one picture, with several threads if there are any.
//!
//! The picture is cut into bands of a few rows, always in the same way. A thread
//! takes a band and does everything for it that takes long: where its
//! macroblocks come from, what remains of them, what a decoder makes of that.
//! Nothing in there needs another band. Once a band and the one above it are
//! done, it can be written. So the stream is the same for any number of threads.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::band::{Band, Coder, Kind, Rules};
use super::codes::Writer;
use super::headers::Opening;
use super::write::write;
use crate::codec::encode_common::crew::{Desk, Mishap, Piece, Work};
use crate::codec::encode_common::plane::Picture;
use crate::codec::mpeg4::picture::Motion;

/// Rows of macroblocks in a band. The first of them only guesses what the
/// vectors above it are, so fewer cost some bits.
const ROWS: usize = 4;

/// A picture that others are predicted from.
pub struct Anchor {
    pub picture: Picture,
    pub motion: Vec<Motion>,
}

/// Bands of finished pictures. Using their memory again saves the time for
/// getting new.
pub type Shelf = Arc<Mutex<Vec<Band>>>;

/// A picture on its way through the encoder.
pub struct Shot {
    pub source: Arc<Picture>,
    /// In macroblocks.
    pub size: (usize, usize),
    /// The samples that a decoder shows.
    pub shown: (i32, i32),
    pub opening: Opening,
    pub rules: Rules,
    pub before: Option<Arc<Anchor>>,
    pub after: Option<Arc<Anchor>>,
    /// How long after the first of these it is, and how long after it the second
    /// one is.
    pub times: [i32; 2],
    /// Vectors count halves of a sample with 1, and quarters with 2.
    pub shift: u32,
    /// Whether it matters what a decoder makes of it.
    pub keeps_samples: bool,
    pub bands: Vec<OnceLock<Band>>,
    written: Vec<OnceLock<Writer>>,
    /// The next band to be coded, and to be written.
    next: [AtomicUsize; 2],
    left: AtomicUsize,
    desk: Arc<Desk>,
    shelf: Shelf,
    mishap: Mishap,
}

/// Everything about a picture that is known before it is coded.
pub struct Plan {
    pub source: Arc<Picture>,
    pub shown: (i32, i32),
    pub opening: Opening,
    pub before: Option<Arc<Anchor>>,
    pub after: Option<Arc<Anchor>>,
    pub times: [i32; 2],
    pub has_quarter_samples: bool,
    pub keeps_samples: bool,
}

impl Shot {
    pub fn new(plan: Plan, desk: Arc<Desk>, shelf: Shelf) -> Self {
        let Plan { source, shown, opening, before, after, times, has_quarter_samples, keeps_samples } = plan;
        let size = (source.luma.width / 16, source.luma.height / 16);
        let count = size.1.div_ceil(ROWS);
        Self {
            source,
            size,
            shown,
            opening,
            rules: Rules::new(opening.scale, opening.f_code),
            before,
            after,
            times,
            shift: 1 + u32::from(has_quarter_samples),
            keeps_samples,
            bands: std::iter::repeat_with(OnceLock::new).take(count).collect(),
            written: std::iter::repeat_with(OnceLock::new).take(count).collect(),
            next: Default::default(),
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

    /// Whether the next band to be written can be.
    fn can_write(&self, index: usize) -> bool {
        let is_coded = |index: usize| self.bands[index].get().is_some();
        index < self.bands.len() && is_coded(index) && (index == 0 || is_coded(index - 1))
    }

    fn code_band(&self, index: usize) {
        let old = self.shelf.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        // Without a band nobody would stop waiting.
        let band = self.mishap.guard(|| Coder::code(self, self.rows(index), old)).unwrap_or_default();
        let _ = self.bands[index].set(band);
        self.desk.tell_all();
    }

    fn write_band(&self, index: usize) {
        let band = |index: usize| self.bands[index].get().expect("it was coded before");
        let above = index.checked_sub(1).map(band);
        let writer = self.mishap.guard(|| write(self, ROWS * index, above, band(index)));
        let _ = self.written[index].set(writer.unwrap_or_default());
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.desk.tell_all();
        }
    }

    /// What was written, behind the header of the picture.
    pub fn finish(&self, mut out: Writer) -> Vec<u8> {
        self.mishap.pass_on();
        for written in &self.written {
            out.append(written.get().expect("every band is written"));
        }
        out.fill();
        out.finish()
    }

    /// Copies the picture as a decoder has it.
    pub fn put_together(&self, out: &mut Picture) {
        let [cb, cr] = &mut out.chroma;
        for (i, plane) in [&mut out.luma, cb, cr].into_iter().enumerate() {
            let bands = self.bands.iter().filter_map(|band| band.get());
            let lines = bands.flat_map(|band| band.planes[i].chunks_exact(plane.width));
            for (y, line) in lines.enumerate() {
                let at = plane.offset(0, y as i32);
                plane.samples[at..at + plane.width].copy_from_slice(line);
            }
        }
    }

    /// Whether the picture has little to do with the one before.
    pub fn is_cut(&self) -> bool {
        let coded = self.bands.iter().filter_map(|band| band.get()).flat_map(|band| &band.coded);
        let count = coded.filter(|coded| coded.kind == Kind::Intra).count();
        5 * count > 3 * self.size.0 * self.size.1
    }

    /// The vectors of the picture, some rows at a time.
    pub fn motion(&self) -> impl Iterator<Item = &[Motion]> {
        self.bands.iter().filter_map(|band| band.get()).map(Band::motion)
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
        let count = self.bands.len();
        // Only one thread at a time asks, so nothing can come in between.
        let [coded, written] = &self.next;
        let index = written.load(Ordering::Relaxed);
        if self.can_write(index) {
            written.store(index + 1, Ordering::Relaxed);
            return Some(Box::new(move |_| self.write_band(index)));
        }
        let index = coded.load(Ordering::Relaxed);
        if index < count {
            coded.store(index + 1, Ordering::Relaxed);
            return Some(Box::new(move |_| self.code_band(index)));
        }
        None
    }

    fn has_piece(&self) -> bool {
        let [coded, written] = &self.next;
        coded.load(Ordering::Relaxed) < self.bands.len() || self.can_write(written.load(Ordering::Relaxed))
    }
}
