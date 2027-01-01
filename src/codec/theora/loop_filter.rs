//! The loop filter (7.10).
//!
//! It goes through the blocks row by row, from below and from the left. For each
//! coded one it filters the left edge, the lower one, and the right and the upper
//! one if the block there is not coded. Each step takes the samples as the ones
//! before left them.

use super::layout::Blocks;
use super::syntax::NOT_CODED;

/// What to add on one side of an edge and take off on the other. Small steps are
/// smoothed away, larger ones less and less: they are part of the picture.
#[inline(always)]
fn change(step: i32, limit: i32) -> i32 {
    let size = step.abs();
    let size = size.min((2 * limit - size).max(0));
    if step < 0 { -size } else { size }
}

/// How two samples at an edge change, for eight places along it. `a` to `d` are
/// the samples across the edge, which is between `b` and `c`.
#[inline(always)]
fn changed(a: &[u8; 8], b: &[u8; 8], c: &[u8; 8], d: &[u8; 8], limit: i16) -> ([u8; 8], [u8; 8]) {
    let (mut new_b, mut new_c) = ([0; 8], [0; 8]);
    for i in 0..8 {
        let [a, b, c, d] = [a[i], b[i], c[i], d[i]].map(i16::from);
        let step = (a - d + 3 * (c - b) + 4) >> 3;
        // Small steps are smoothed away, larger ones less and less: they are part
        // of the picture.
        let size = step.abs();
        let size = size.min((2 * limit - size).max(0));
        let change = if step < 0 { -size } else { size };
        new_b[i] = (b + change).clamp(0, 255) as u8;
        new_c[i] = (c - change).clamp(0, 255) as u8;
    }
    (new_b, new_c)
}

/// Filters across the edge on the left of `at`, for eight lines.
#[inline(always)]
fn filter_across(samples: &mut [u8], stride: usize, at: usize, limit: i16) {
    let lines = &mut samples[at - 2..][..7 * stride + 4];
    // The four samples of a line are one number, so no sample is moved on its own.
    let mut numbers = [0u32; 8];
    for (i, number) in numbers.iter_mut().enumerate() {
        *number = u32::from_le_bytes(*lines[i * stride..].first_chunk().expect("four samples"));
    }
    let limit = i32::from(limit);
    for number in &mut numbers {
        let [a, b, c, d] = [0, 8, 16, 24].map(|shift| (*number >> shift & 255) as i32);
        let change = change((a - d + 3 * (c - b) + 4) >> 3, limit);
        let (b, c) = ((b + change).clamp(0, 255), (c - change).clamp(0, 255));
        *number = *number & 0xff00_00ff | (b << 8 | c << 16) as u32;
    }
    for (i, number) in numbers.iter().enumerate() {
        lines[i * stride..][1..3].copy_from_slice(&number.to_le_bytes()[1..3]);
    }
}

/// Filters across the edge below `at`, for eight columns.
#[inline(always)]
fn filter_up(samples: &mut [u8], stride: usize, at: usize, limit: i16) {
    let line = |number: usize| samples[at + number * stride - 2 * stride..].first_chunk::<8>().expect("eight samples");
    let (b, c) = changed(line(0), line(1), line(2), line(3), limit);
    samples[at - stride..][..8].copy_from_slice(&b);
    samples[at..][..8].copy_from_slice(&c);
}

/// Filters row `y` of blocks, whose first line starts at `at` in `samples`. The
/// row above has to be there already.
#[inline(always)]
pub fn filter_row(samples: &mut [u8], stride: usize, at: usize, sources: &Blocks<u8>, y: usize, limit: u8) {
    let limit = i16::from(limit);
    let first = sources.at(0, y);
    let columns = sources.stride - 2;
    let row = &sources.values[first..first + columns + 1];
    let above = &sources.values[first + sources.stride..][..columns];
    for x in 0..columns {
        if row[x] == NOT_CODED {
            continue;
        }
        let at = at + 8 * x;
        if x > 0 {
            filter_across(samples, stride, at, limit);
        }
        if y > 0 {
            filter_up(samples, stride, at, limit);
        }
        if row[x + 1] == NOT_CODED {
            filter_across(samples, stride, at + 8, limit);
        }
        if above[x] == NOT_CODED {
            filter_up(samples, stride, at + 8 * stride, limit);
        }
    }
}
