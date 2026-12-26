//! Looking at a picture before it is coded: how much it differs from the one
//! before, see [`super::scene`], and where its texture is, see
//! [`super::adaptive`]. Each row of macroblocks on its own, so that several
//! threads can share the work.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use super::adaptive::{measure_row, Texture};
use super::crew::{Mishap, Piece, Work};
use super::planes::Picture;
use super::scene::{Small, SmallRow, Sums};

/// One picture to look at.
pub(super) struct Look {
    source: Arc<Picture>,
    before: Option<Arc<Small>>,
    /// Whether anyone wants to know about the texture.
    texture: bool,
    next: AtomicUsize,
    small: Vec<OnceLock<SmallRow>>,
    seen: Vec<OnceLock<(Sums, Vec<f32>)>>,
    mishap: Mishap,
}

impl Look {
    pub(super) fn new(source: Arc<Picture>, before: Option<Arc<Small>>, texture: bool) -> Self {
        let rows = source.luma.height / 16;
        Look {
            source,
            before,
            texture,
            next: AtomicUsize::new(0),
            small: std::iter::repeat_with(OnceLock::new).take(rows).collect(),
            seen: std::iter::repeat_with(OnceLock::new).take(rows).collect(),
            mishap: Mishap::default(),
        }
    }

    fn row(&self, y: usize) {
        let luma = &self.source.luma;
        let (small, _) = self.small[y].get_or_init(|| Small::row(&self.source, y));
        // Rows are taken from the top, so somebody is at that one already.
        let above = y.checked_sub(1).map(|y| self.small[y].wait().0.as_slice());
        let sums = Sums::of_row(small, above, y, self.before.as_deref());
        let texture = if self.texture { measure_row(luma, y) } else { Vec::new() };
        let _ = self.seen[y].set((sums, texture));
    }

    /// The picture in small, its differences to the one before, and its
    /// texture. Waits for rows that others are still at.
    pub(super) fn result(&self) -> (Small, Sums, Option<Texture>) {
        self.mishap.pass_on();
        let rows = self.small.iter().map(OnceLock::wait);
        let small = Small::new(rows, self.source.luma.width);
        let mut sums = Sums::default();
        self.seen.iter().for_each(|row| sums.add(row.wait().0));
        let texture = || Texture::new(self.seen.iter().map(|row| row.wait().1.as_slice()));
        (small, sums, self.texture.then(texture))
    }
}

impl Work for Look {
    /// Whoever comes takes rows until there are none left. The caller of the
    /// encoder waits for this.
    fn take(self: Arc<Self>) -> Option<Piece> {
        self.has_piece().then(|| -> Piece { Box::new(move |_| self.rows()) })
    }

    fn has_piece(&self) -> bool {
        self.next.load(Ordering::Relaxed) < self.small.len()
    }
}

impl Look {
    pub(super) fn rows(&self) {
        loop {
            let y = self.next.fetch_add(1, Ordering::Relaxed);
            if y >= self.small.len() {
                break;
            }
            if self.mishap.guard(|| self.row(y)).is_none() {
                // So that nobody waits for ever.
                let _ = self.small[y].set((vec![0; self.source.luma.width], Default::default()));
                let _ = self.seen[y].set(Default::default());
            }
        }
    }
}
