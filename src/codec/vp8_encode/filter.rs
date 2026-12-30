//! The loop filter: how strong it should be, and what comes out of it.
//!
//! The filter itself is the decoder's. What it makes better or worse depends on
//! the picture, so some strengths are tried on some rows of macroblocks, and the
//! one that comes closest to the source is taken.

use super::interp::MARGIN;
use super::syntax::{Header, State};
use crate::codec::encode_common::cost::ssd;
use crate::codec::encode_common::plane::{Picture, Plane};
use crate::codec::vp8::header::{FilterMode, FrameHeader, HeaderState};
use crate::codec::vp8::loop_filter::{Filter, FrameFilter};
use crate::codec::vp8::modes::Macroblock;

/// What the filter has to know of a macroblock.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub kind: FilterMode,
    pub reference: u8,
    pub segment: u8,
    pub is_filled: bool,
}

/// A row of macroblocks before the filter: its samples by plane, in lines without a
/// margin.
#[derive(Default)]
pub struct Strip {
    pub planes: [Vec<u8>; 3],
    pub marks: Vec<Mark>,
}

pub fn planes(picture: &Picture) -> [&Plane; 3] {
    let [cb, cr] = &picture.chroma;
    [&picture.luma, cb, cr]
}

pub fn planes_mut(picture: &mut Picture) -> [&mut Plane; 3] {
    let [cb, cr] = &mut picture.chroma;
    [&mut picture.luma, cb, cr]
}

/// How high a row of macroblocks is in each plane.
const HIGH: [usize; 3] = [16, 8, 8];

/// The decoder's filter for a frame with this header.
pub fn filter_of(header: &Header) -> Option<FrameFilter> {
    // It only comes from what the decoder has read, so it gets to read a frame that
    // says this much and is empty.
    let header = Header { has_map: false, partitions: 0, ..header.clone() };
    let state = State::default();
    let first = header.write(&state, &state.tokens, &state.table).finish();
    let frame = header.frame(&first, &[Vec::new()]);
    let parsed = FrameHeader::parse(&frame, &mut HeaderState::default());
    FrameFilter::new(&parsed.expect("written just now").0)
}

fn filters(filter: &FrameFilter, marks: &[Mark]) -> Vec<Filter> {
    let mut like = Macroblock::default();
    let one = |mark: &Mark| {
        (like.kind, like.reference, like.segment) = (mark.kind, mark.reference, mark.segment);
        filter.of(&like, mark.is_filled)
    };
    marks.iter().map(one).collect()
}

/// A picture that is put together and filtered, row by row from the top.
pub struct Filtering {
    /// Without its samples, which are next to it.
    picture: Picture,
    samples: [Vec<u8>; 3],
    filter: Option<FrameFilter>,
    /// How many rows there are so far.
    pub rows: usize,
}

impl Filtering {
    pub fn new((columns, rows): (usize, usize), filter: Option<FrameFilter>) -> Self {
        let mut picture = Picture::new(16 * columns, 16 * rows, MARGIN);
        let samples = planes_mut(&mut picture).map(|plane| std::mem::take(&mut plane.samples));
        Filtering { picture, samples, filter, rows: 0 }
    }

    /// Adds the next row.
    pub fn add(&mut self, strip: &Strip) {
        let planes = planes(&self.picture);
        let strides = planes.map(|plane| plane.stride);
        let at = [0, 1, 2].map(|i| planes[i].offset(0, (self.rows * HIGH[i]) as i32));
        for (i, (samples, plane)) in self.samples.iter_mut().zip(&strip.planes).enumerate() {
            let wide = HIGH[i] * strip.marks.len();
            for (to, from) in samples[at[i]..].chunks_mut(strides[i]).zip(plane.chunks_exact(wide)) {
                to[..wide].copy_from_slice(from);
            }
        }
        if let Some(filter) = &self.filter {
            filter.filter_row(&mut self.samples, at, strides, &filters(filter, &strip.marks), self.rows == 0);
        }
        self.rows += 1;
    }

    /// The picture, once all rows are there.
    pub fn finish(mut self) -> Picture {
        for (plane, samples) in planes_mut(&mut self.picture).into_iter().zip(self.samples) {
            plane.samples = samples;
            plane.extend(0..plane.height);
        }
        self.picture
    }
}

/// The squared error of a row after this filter. The lines above it are taken as
/// they are before the filter.
pub fn error_of(
    strips: &[Strip],
    row: usize,
    filter: Option<&FrameFilter>,
    source: &Picture,
    band: &mut [Vec<u8>; 3],
) -> u64 {
    let strip = &strips[row];
    let columns = strip.marks.len();
    let strides = HIGH.map(|high| high * columns);
    for (i, band) in band.iter_mut().enumerate() {
        band.clear();
        if let Some(above) = row.checked_sub(1) {
            band.extend_from_slice(&strips[above].planes[i]);
        }
        band.extend_from_slice(&strip.planes[i]);
    }
    let at = if row == 0 { [0; 3] } else { [0, 1, 2].map(|i| HIGH[i] * strides[i]) };
    if let Some(filter) = filter {
        filter.filter_row(band, at, strides, &filters(filter, &strip.marks), row == 0);
    }
    let mut sum = 0;
    for (i, plane) in planes(source).into_iter().enumerate() {
        for (y, line) in band[i][at[i]..].chunks_exact(strides[i]).enumerate() {
            let there = plane.row(row * HIGH[i] + y);
            let pairs = line.as_chunks::<8>().0.iter().zip(there.as_chunks::<8>().0);
            sum += pairs.map(|(a, b)| u64::from(ssd(a, b))).sum::<u64>();
        }
    }
    sum
}

/// A search for the best level: which ones to try next.
pub struct Levels {
    /// Every level that was tried, with its error.
    known: Vec<(u8, u64)>,
    step: u8,
}

impl Levels {
    /// The first ones to try, around a guess.
    pub fn begin(guess: u8, step: u8) -> (Self, Vec<u8>) {
        let mut levels = vec![guess.saturating_sub(step), guess, (guess + step).min(63)];
        levels.dedup();
        (Levels { known: Vec::new(), step }, levels)
    }

    /// Hears of errors, and says what to try next; nothing if the search is over.
    pub fn next(&mut self, found: impl Iterator<Item = (u8, u64)>) -> Vec<u8> {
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

    pub fn best(&self) -> u8 {
        self.known.iter().min_by_key(|&&(level, error)| (error, level)).map_or(0, |&(level, _)| level)
    }
}

/// How far apart the levels are that are tried around the one that a picture has,
/// for the next one.
pub const APART: u8 = 6;

/// Where the lowest error probably is, going by those at three levels: [`APART`] below
/// one, that one, and as much above.
pub fn lowest([(below, low), (level, middle), (above, high)]: [(u8, u64); 3]) -> u8 {
    let slope = |at: u8, error: u64| (error as f64 - middle as f64) / (f64::from(at) - f64::from(level));
    let (down, up) = (f64::from(below) - f64::from(level), f64::from(above) - f64::from(level));
    let (left, right) = (slope(below, low), slope(above, high));
    // The lowest point of the parabola through all three, if it has one.
    let bend = (right - left) / (up - down);
    let shift = if bend > 0.0 && down < 0.0 && up > 0.0 {
        ((left - bend * down) / (-2.0 * bend)).clamp(2.0 * down, 2.0 * up)
    } else if low < middle.min(high) {
        down
    } else if high < middle {
        up
    } else {
        0.0
    };
    (f64::from(level) + shift).round().clamp(0.0, 63.0) as u8
}

/// The rows that are worth trying levels on: some, spread over the picture.
pub fn sample_rows(rows: usize, most: usize) -> Vec<usize> {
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
    fn three_levels_show_the_way_to_the_lowest_error() {
        let look = |level: u8, lowest: f64| {
            let around = [level.saturating_sub(APART), level, (level + APART).min(63)];
            super::lowest(around.map(|level| (level, 1000 + (100.0 * (f64::from(level) - lowest).powi(2)) as u64)))
        };
        assert_eq!([look(20, 20.0), look(20, 22.0), look(20, 16.0), look(60, 58.0)], [20, 22, 16, 58]);
        // No further than twice the distance.
        assert_eq!([look(20, 50.0), look(20, 1.0)], [32, 8]);
        // At the ends, and where all are alike.
        assert!(look(0, 0.0) <= 1 && look(63, 63.0) >= 62);
        assert_eq!(super::lowest([(14, 5), (20, 5), (26, 5)]), 20);
    }

    #[test]
    fn rows_are_spread_over_the_picture() {
        assert_eq!(sample_rows(3, 5), [0, 1, 2]);
        assert_eq!(sample_rows(17, 4), [2, 6, 10, 14]);
        assert_eq!(sample_rows(1, 4), [0]);
    }
}
