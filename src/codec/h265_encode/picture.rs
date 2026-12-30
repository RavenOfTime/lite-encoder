//! Pictures on their way to being finished, and as others are predicted from
//! them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::cost::Block;
use super::interp::{between, round, Fine, Halves, ROW};
use super::plane::{Mv, Picture, Plane};
use super::sao::{self, Correction, Region};
use super::field::SHIFT;

/// Samples repeated around a luma plane. Vectors may point so far outside the
/// picture that a block of 64 samples is just beyond it, and the filters need
/// some more.
pub(super) const MARGIN: usize = 80;

/// The lines that filtering the next row still changes or reads, of luma and of
/// chroma.
pub(super) const BEHIND: [usize; 3] = [4, 2, 2];

/// Lines in a band: those in which a block may start, and as many more as the
/// largest one reaches down with what its filters read.
const STEP: usize = 64;
const LINES: usize = STEP + 64 + 8;

/// The luma itself, and that half a sample to the right, half a sample below,
/// and both.
const LUMA_PLANES: usize = 4;

/// A picture that is put together row by row, by one thread at a time.
#[derive(Clone)]
pub(super) struct Canvas {
    /// After deblocking, and after the corrections as well.
    pub(super) deblocked: Picture,
    pub(super) picture: Picture,
    /// The luma between samples, see [`Reference::about`], for those that others are
    /// predicted from.
    between: Box<[Plane; 3]>,
    /// Luma lines there are of it, those above the picture included.
    between_ready: usize,
    bench: Box<(Halves, Fine)>,
    /// How many lines of luma are finished.
    ready: usize,
    /// How many bands a [`Reference`] has got.
    given: usize,
}

impl Canvas {
    /// `width` and `height` are those of the picture as it is coded.
    pub(super) fn new(width: usize, height: usize) -> Self {
        let picture = Picture::new(width, height, MARGIN);
        let between = Box::new(std::array::from_fn(|_| Plane::new(width, height, MARGIN)));
        let bench = Box::new((Halves::default(), [0; ROW * ROW]));
        Canvas { deblocked: Picture::new(width, height, 0), picture, between, between_ready: 0, bench, ready: 0, given: 0 }
    }

    pub(super) fn start_over(&mut self) {
        (self.ready, self.given, self.between_ready) = (0, 0, 0);
    }

    /// Corrects what is deblocked for good now that the row of coding tree
    /// blocks which ends at luma line `bottom` is, `side` samples wide each.
    /// `corrections` are those of the row before and of this one.
    pub(super) fn correct(&mut self, corrections: [&[Correction]; 2], top: usize, bottom: usize, side: usize) {
        let height = self.picture.luma.height;
        let behind = if bottom == height { [0; 3] } else { BEHIND };
        for component in 0..3 {
            let shift = SHIFT[component];
            let (from, to) = match component {
                0 => (&self.deblocked.luma, &mut self.picture.luma),
                _ => (&self.deblocked.chroma[component - 1], &mut self.picture.chroma[component - 1]),
            };
            let (top, bottom, side) = (top >> shift, bottom >> shift, side >> shift);
            let ranges = [(top.saturating_sub(BEHIND[component]), top), (top, bottom - behind[component])];
            for (corrections, (first, end)) in corrections.into_iter().zip(ranges) {
                if first == end {
                    continue;
                }
                for (x, correction) in (0..from.width).step_by(side).zip(corrections) {
                    let region = Region { x, y: first, width: side.min(from.width - x), height: end - first };
                    sao::apply(from, to, region, &correction.components[component]);
                }
            }
        }
        let ready = bottom - behind[0];
        self.picture.luma.extend(self.ready..ready);
        for plane in &mut self.picture.chroma {
            plane.extend(self.ready / 2..ready / 2);
        }
        self.ready = ready;
    }

    /// Fills in what lies between the samples of the lines that are finished.
    fn fill_between(&mut self) {
        let luma = &self.picture.luma;
        // The filters read three lines above and four below.
        let end = match self.ready == luma.height {
            true => luma.height + 2 * MARGIN - 4,
            false => self.ready + MARGIN - 4,
        };
        let (halves, fine) = &mut *self.bench;
        let mut top = self.between_ready.max(3);
        while top < end {
            let lines = (end - top).min(ROW);
            // As many columns are left out on either side, so that what remains
            // divides by eight.
            for left in (4..luma.stride - 4).step_by(ROW) {
                let size = ((luma.stride - 4 - left).min(ROW), lines);
                let from = Block::new(&luma.samples[(top - 3) * luma.stride + left - 3..], luma.stride);
                for (plane, phase) in self.between.iter_mut().zip([(2, 0), (0, 2), (2, 2)]) {
                    between(true, from, phase, size, halves, fine);
                    let stride = plane.stride;
                    round(fine, None, size, &mut plane.samples[top * stride + left..], stride);
                }
            }
            top += lines;
        }
        self.between_ready = end;
    }

    /// Hands over the bands that are complete and were not before.
    pub(super) fn give(&mut self, reference: &Reference) {
        self.fill_between();
        let Picture { luma, chroma: [cb, cr] } = &self.picture;
        let done = if self.ready == luma.height { usize::MAX } else { self.ready + MARGIN };
        while self.given < reference.bands.len() && self.given * STEP + LINES <= done {
            let mut band = reference.buffer();
            let first = self.given * STEP;
            let [across, down, both] = &*self.between;
            let whole = [luma, across, down, both].map(|plane| (plane, first, LINES));
            let half = [cb, cr].map(|plane| (plane, first / 2, LINES / 2));
            for (plane, first, lines) in whole.into_iter().chain(half) {
                // The last bands end below the margin, where nothing is read.
                let end = band.len() + lines * plane.stride;
                let from = &plane.samples[first * plane.stride..];
                band.extend_from_slice(&from[..from.len().min(lines * plane.stride)]);
                band.resize(end, 0);
            }
            let _ = reference.bands[self.given].set(band);
            self.given += 1;
            reference.ready.store(self.given, Ordering::SeqCst);
        }
    }
}

/// Everything that prediction reads of a finished picture.
///
/// It comes in bands that overlap, margins included, so that any block lies
/// within a single one. Each is handed over once, complete. That way the next
/// picture can already be predicted from the upper part while the lower one is
/// still being coded.
#[derive(Debug)]
pub(super) struct Reference {
    bands: Vec<OnceLock<Vec<u8>>>,
    /// How many of them are there.
    ready: AtomicUsize,
    /// Buffers of the picture that was in here before.
    spare: Mutex<Vec<Vec<u8>>>,
    /// Of luma, without the margins.
    height: usize,
    stride: usize,
}

impl Reference {
    pub(super) fn new(width: usize, height: usize) -> Self {
        Reference {
            bands: std::iter::repeat_with(OnceLock::new).take((height + 2 * MARGIN).div_ceil(STEP)).collect(),
            ready: AtomicUsize::new(0),
            spare: Mutex::default(),
            height,
            stride: width + 2 * MARGIN,
        }
    }

    /// Takes everything back.
    pub(super) fn clear(&mut self) {
        *self.ready.get_mut() = 0;
        let spare = self.spare.get_mut().unwrap_or_else(PoisonError::into_inner);
        spare.extend(self.bands.iter_mut().filter_map(OnceLock::take));
    }

    /// An empty buffer for a band.
    fn buffer(&self) -> Vec<u8> {
        let mut buffer = self.spare.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        buffer.clear();
        buffer
    }

    /// The part that has to be there so that blocks may begin as far down as
    /// this line of luma, and how far they may then begin at most.
    pub(super) fn part_for(&self, line: usize) -> (usize, i32) {
        let last = self.bands.len() - 1;
        let band = (line + MARGIN) / STEP;
        if band >= last {
            (last, self.height as i32 + 8)
        } else {
            (band, (band * STEP + STEP - 1) as i32 - MARGIN as i32)
        }
    }

    /// Whether this part of it is there.
    pub(super) fn has(&self, part: usize) -> bool {
        self.ready.load(Ordering::SeqCst) > part
    }

    /// Samples of a component from column `x` and row `y` on, of up to 64 lines
    /// of luma or 32 of chroma and what filters read around them.
    #[inline(always)]
    pub(super) fn block(&self, component: usize, x: i32, y: i32) -> Block<'_> {
        let shift = SHIFT[component];
        let (margin, step, stride) = (MARGIN >> shift, STEP >> shift, self.stride >> shift);
        let (x, y) = ((x + margin as i32) as usize, (y + margin as i32) as usize);
        let band = self.bands[y / step].get().expect("vectors stay within what is ready");
        let luma = LUMA_PLANES * LINES * self.stride;
        let before = [0, luma, luma + LINES / 2 * stride][component];
        Block::new(&band[before + y % step * stride + x..], stride)
    }

    /// About the luma that a block with this vector comes from: that of one
    /// place, or the mean of two. Quarter samples are taken to lie in the middle
    /// between whole and half ones, as they do in H.264, spec 8.4.2.2.1 there.
    /// The filters of H.265 make something a little sharper.
    #[inline(always)]
    pub(super) fn about(&self, x: i32, y: i32, mv: Mv) -> (Block<'_>, Option<Block<'_>>) {
        const WHOLE: usize = 0;
        const ACROSS: usize = 1;
        const DOWN: usize = 2;
        const BOTH: usize = 3;
        type Place = (usize, i32, i32);
        const PLACES: [[(Place, Option<Place>); 4]; 4] = [
            [
                ((WHOLE, 0, 0), None),
                ((WHOLE, 0, 0), Some((ACROSS, 0, 0))),
                ((ACROSS, 0, 0), None),
                ((ACROSS, 0, 0), Some((WHOLE, 1, 0))),
            ],
            [
                ((WHOLE, 0, 0), Some((DOWN, 0, 0))),
                ((ACROSS, 0, 0), Some((DOWN, 0, 0))),
                ((ACROSS, 0, 0), Some((BOTH, 0, 0))),
                ((ACROSS, 0, 0), Some((DOWN, 1, 0))),
            ],
            [
                ((DOWN, 0, 0), None),
                ((DOWN, 0, 0), Some((BOTH, 0, 0))),
                ((BOTH, 0, 0), None),
                ((BOTH, 0, 0), Some((DOWN, 1, 0))),
            ],
            [
                ((DOWN, 0, 0), Some((WHOLE, 0, 1))),
                ((DOWN, 0, 0), Some((ACROSS, 0, 1))),
                ((BOTH, 0, 0), Some((ACROSS, 0, 1))),
                ((DOWN, 1, 0), Some((ACROSS, 0, 1))),
            ],
        ];
        let margin = MARGIN as i32;
        let x = (x + margin + (i32::from(mv.x) >> 2)) as usize;
        let y = (y + margin + (i32::from(mv.y) >> 2)) as usize;
        let band = self.bands[y / STEP].get().expect("vectors stay within what is ready");
        let start = y % STEP * self.stride + x;
        let block = |(plane, right, below): Place| {
            Block::new(&band[plane * LINES * self.stride + start + below as usize * self.stride + right as usize..], self.stride)
        };
        let (first, second) = PLACES[mv.y as usize & 3][mv.x as usize & 3];
        (block(first), second.map(block))
    }
}

/// Copies a row of coding tree blocks into a picture.
pub(super) fn copy_row(from: &Plane, to: &mut Plane, top: usize) {
    for y in 0..from.height.min(to.height - top) {
        let width = to.width;
        let start = to.offset(0, (top + y) as i32);
        to.samples[start..][..width].copy_from_slice(&from.row(y)[..width]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a row of blocks waits for has every line where one of them may
    /// begin. Otherwise it would depend on the threads whether it is there.
    #[test]
    fn blocks_only_begin_in_bands_that_were_waited_for() {
        for height in [8, 64, 360, 1080] {
            let reference = Reference::new(64, height);
            let band_of = |line: i32| (line + MARGIN as i32) as usize / STEP;
            for line in 0..height + 200 {
                let (part, lowest) = reference.part_for(line);
                assert!(part < reference.bands.len() && band_of(lowest) <= part, "{height}: {line} to {lowest}, {part}");
                assert!(lowest >= line.min(height) as i32, "{height}: {line} to {lowest}");
                // All that is there may be used.
                assert!(part + 1 == reference.bands.len() || band_of(lowest + 1) > part, "{height}: {line} to {lowest}");
            }
        }
    }
}
