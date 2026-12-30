//! The loop filter: how strong it should be, and what comes out of it.
//!
//! The filter itself is the decoder's. What it makes better or worse depends on
//! the picture, so some strengths are tried on some rows of superblocks, and the
//! one that comes closest to the source is taken.


use super::measure::squares_of_rows;
use crate::codec::encode_common::plane::{Picture, Plane};
use crate::codec::vp9::header::{FrameHeader, LoopFilter};
use crate::codec::vp9::loop_filter::FrameFilter;
use crate::codec::vp9::modes::ModeRow;
use crate::codec::vp9::picture::ABOVE;

/// The samples of a row of superblocks of one tile column, before the filter.
/// Lines are whole superblocks long.
#[derive(Default)]
pub(super) struct Strip {
    pub(super) planes: [Vec<u8>; 3],
    pub(super) strides: [usize; 3],
}

/// The rows of a picture as they come out of the coding.
pub(super) struct Rows {
    /// For each row its tile columns, from left to right.
    pub(super) strips: Vec<Vec<Strip>>,
    pub(super) modes: Vec<Vec<ModeRow>>,
}

/// Lines of all three planes, [`ABOVE`] of them from the row before.
type Band = [Vec<u8>; 3];

/// Pictures of this size with a margin that vectors may point into: 64 samples
/// of a block that is just outside, the filter's taps, and what a picture is
/// short of whole blocks of 8x8.
pub(super) fn blank(width: usize, height: usize) -> Picture {
    const MARGIN: usize = 96;
    let chroma = Plane::new(width.div_ceil(2), height.div_ceil(2), MARGIN / 2);
    Picture { luma: Plane::new(width, height, MARGIN), chroma: [chroma.clone(), chroma] }
}

pub(super) fn planes(picture: &Picture) -> [&Plane; 3] {
    let [cb, cr] = &picture.chroma;
    [&picture.luma, cb, cr]
}

pub(super) fn planes_mut(picture: &mut Picture) -> [&mut Plane; 3] {
    let [cb, cr] = &mut picture.chroma;
    [&mut picture.luma, cb, cr]
}

impl Rows {
    fn strides(&self) -> [usize; 3] {
        std::array::from_fn(|plane| self.strips[0].iter().map(|strip| strip.strides[plane]).sum())
    }

    /// Fills `band` with a row, below its first lines.
    fn lay_out(&self, row: usize, strides: [usize; 3], band: &mut Band) {
        for (plane, (out, stride)) in band.iter_mut().zip(strides).enumerate() {
            let lines = 64 >> usize::from(plane > 0);
            out.resize((ABOVE + lines) * stride, 0);
            let mut left = 0;
            for strip in &self.strips[row] {
                let wide = strip.strides[plane];
                let lines = out[ABOVE * stride..].chunks_exact_mut(stride);
                for (out, line) in lines.zip(strip.planes[plane].chunks_exact(wide)) {
                    out[left..left + wide].copy_from_slice(line);
                }
                left += wide;
            }
        }
    }

    /// Filters the whole picture.
    pub(super) fn filter(&self, header: &FrameHeader) -> Picture {
        let filter = FrameFilter::new(header);
        let strides = self.strides();
        let mut picture = blank(header.width as usize, header.height as usize);
        let mut band = Band::default();
        for row in 0..self.strips.len() {
            // The last lines so far are not finished: this row still changes
            // them.
            for (samples, stride) in band.iter_mut().zip(strides) {
                let end = samples.len();
                if end > 0 {
                    samples.copy_within(end - ABOVE * stride.., 0);
                }
            }
            self.lay_out(row, strides, &mut band);
            if let Some(filter) = &filter {
                filter.row(&mut band, strides, self.modes[row].iter());
            }
            for (plane, (out, (samples, stride))) in
                planes_mut(&mut picture).into_iter().zip(band.iter().zip(strides)).enumerate()
            {
                let first = (row * 64) >> usize::from(plane > 0);
                let skipped = if row == 0 { ABOVE } else { 0 };
                let last = row + 1 == self.strips.len();
                let lines = samples.chunks_exact(stride).skip(skipped);
                let count = samples.len() / stride - skipped - if last { 0 } else { ABOVE };
                let first = first + skipped - ABOVE;
                for (y, line) in lines.take(count).enumerate().take_while(|(y, _)| first + y < out.height) {
                    let at = out.offset(0, (first + y) as i32);
                    let width = out.width;
                    out.samples[at..at + width].copy_from_slice(&line[..width]);
                }
            }
        }
        for plane in planes_mut(&mut picture) {
            plane.extend(0..plane.height);
        }
        picture
    }

    /// The squared error of a row if it is filtered at this level. The lines
    /// above it are taken as they are before the filter.
    pub(super) fn error_at(&self, header: &FrameHeader, level: u8, row: usize, source: &Picture, band: &mut Band) -> u64 {
        let strides = self.strides();
        if row > 0 {
            self.lay_out(row - 1, strides, band);
            for (samples, stride) in band.iter_mut().zip(strides) {
                let end = samples.len();
                samples.copy_within(end - ABOVE * stride.., 0);
            }
        }
        self.lay_out(row, strides, band);
        let header = FrameHeader { loop_filter: LoopFilter { level, ..header.loop_filter }, ..header.clone() };
        if let Some(filter) = FrameFilter::new(&header) {
            filter.row(band, strides, self.modes[row].iter());
        }
        let mut sum = 0;
        for (plane, (source, (samples, stride))) in
            planes(source).into_iter().zip(band.iter().zip(strides)).enumerate()
        {
            let lines = 64 >> usize::from(plane > 0);
            let rows = row * lines..((row + 1) * lines).min(source.height);
            sum += squares_of_rows(&samples[ABOVE * stride..], stride, source, rows);
        }
        sum
    }
}

/// A search for the best level: which ones to try next.
pub(super) struct Levels {
    /// Every level that was tried, with its error.
    known: Vec<(u8, u64)>,
    step: u8,
}

impl Levels {
    /// The first ones to try, around a guess.
    pub(super) fn begin(guess: u8, step: u8) -> (Self, Vec<u8>) {
        let mut levels = vec![guess.saturating_sub(step), guess, (guess + step).min(63)];
        levels.dedup();
        (Levels { known: Vec::new(), step }, levels)
    }

    /// Hears of errors, and says what to try next; nothing if the search is
    /// over.
    pub(super) fn next(&mut self, found: impl Iterator<Item = (u8, u64)>) -> Vec<u8> {
        self.known.extend(found);
        loop {
            let best = self.best();
            let around = [best.saturating_sub(self.step), (best + self.step).min(63)];
            let new = |level: &u8| !self.known.iter().any(|(known, _)| known == level);
            let levels: Vec<u8> = around.into_iter().filter(new).collect();
            if !levels.is_empty() {
                return levels;
            }
            if self.step <= 1 {
                return Vec::new();
            }
            self.step /= 2;
        }
    }

    pub(super) fn best(&self) -> u8 {
        self.known.iter().min_by_key(|&&(level, error)| (error, level)).map_or(0, |&(level, _)| level)
    }
}

/// The rows that are worth trying levels on: some, spread over the picture.
pub(super) fn sample_rows(rows: usize, most: usize) -> Vec<usize> {
    let count = rows.min(most);
    (0..count).map(|i| (2 * i + 1) * rows / (2 * count)).collect()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_search_ends_at_the_lowest_error() {
        for lowest in [0u8, 1, 7, 20, 33, 62, 63] {
            let error = |level: u8| u64::from(level.abs_diff(lowest)).pow(2);
            let (mut search, mut levels) = Levels::begin(20, 8);
            while !levels.is_empty() {
                assert!(levels.iter().all(|&level| level < 64));
                levels = search.next(levels.into_iter().map(|level| (level, error(level))));
            }
            assert_eq!(search.best(), lowest);
        }
    }

    #[test]
    fn rows_are_spread_over_the_picture() {
        assert_eq!(sample_rows(3, 5), [0, 1, 2]);
        assert_eq!(sample_rows(17, 4), [2, 6, 10, 14]);
        assert_eq!(sample_rows(1, 4), [0]);
    }
}
