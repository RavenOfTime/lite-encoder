//! Intra prediction, 8.3, with samples of any depth and for planes of any
//! shape.
//!
//! [`super::super::intra`] spells the modes out like the standard. Here the
//! samples around a block are one row, from the lowest one to the left, round
//! the corner, to the last one above. All directional modes then take means of
//! two or three neighbours in that row, and differ only in which of them go
//! where.

use super::super::intra::{Intra16x16Mode, IntraChromaMode, IntraNxNMode};
use super::super::neighbour::{luma_4x4_index, MbAddr};
use super::super::recon::Place;
use super::super::state::PictureState;
use super::super::format::Format;
use super::super::window::Window;
use super::Wide;

/// Where the samples around a macroblock are in one plane, as far as it may
/// predict from them.
pub struct Rim {
    place: Place,
    /// The first of those above, of those further to the right, and the one at
    /// the corner.
    above: Option<usize>,
    above_right: Option<usize>,
    corner: Option<usize>,
    /// The one to the left of each line, and a bit for each that is there.
    left: [usize; 16],
    has_left: u16,
}

impl Rim {
    pub fn new<const INTERLACED: bool>(
        window: &Window<INTERLACED, Wide>,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        plane: usize,
        place: Place,
        constrained: bool,
    ) -> Self {
        let n = &state.neighbours;
        let usable = |&mb: &MbAddr| !constrained || state.get(mb).is_intra();
        if !n.in_pairs() {
            // The lines above and the columns beside it follow on.
            let above = place.first.wrapping_sub(place.stride);
            let has_left = n.mb_a(addr).filter(usable).is_some();
            return Self {
                place,
                above: n.mb_b(addr).filter(usable).map(|_| above),
                above_right: n.mb_c(addr).filter(usable).map(|_| above + 16),
                corner: n.mb_d(addr).filter(usable).map(|_| above - 1),
                left: std::array::from_fn(|y| (place.first + y * place.stride).wrapping_sub(1)),
                has_left: if has_left { 0xffff } else { 0 },
            };
        }
        let (columns, lines) = window.format.mb_sizes()[plane];
        // Table 6-4 only asks for the height, so a plane that is half as wide
        // as luma and as high can go by luma.
        let squeezed = usize::from(columns < lines);
        let find = |x: i32, y: i32| {
            let at = match lines {
                16 => n.luma_location(addr, x, y),
                _ => n.chroma_location(addr, x, y),
            }?;
            if !usable(&at.mb) {
                return None;
            }
            let (pair, half) = n.pair_of(at.mb);
            let line = match n.is_field(pair) {
                true => 2 * at.y + half,
                false => half * lines + at.y,
            };
            let (x, y) = (n.mb_x(pair) * columns + (at.x >> squeezed), n.mb_y(pair) * lines + line);
            Some(window.at(plane, x, y))
        };
        let mut rim = Self {
            place,
            above: find(0, -1),
            above_right: if columns == 16 { find(16, -1) } else { None },
            corner: find(-1, -1),
            left: [0; 16],
            has_left: 0,
        };
        for y in 0..lines {
            if let Some(at) = find(-1, y as i32) {
                rim.left[y] = at;
                rim.has_left |= 1 << y;
            }
        }
        rim
    }

    /// Whether all these lines have a sample to the left.
    #[inline(always)]
    fn beside(&self, first: usize, lines: usize) -> bool {
        let wanted = ((1u32 << lines) - 1) << first;
        u32::from(self.has_left) & wanted == wanted
    }
}

/// The row of samples around a block of `N` lines, from below on the left to
/// above on the right: `N` to the left, the corner, and `2 * N` above. There is
/// a copy of the last one at both ends.
struct Around {
    row: [i32; 27],
    has_left: bool,
    has_corner: bool,
    has_above: bool,
}

impl Around {
    /// Around the block with its first sample at `(x, y)` in the macroblock.
    #[inline(always)]
    fn new<const N: usize>(samples: &[u16], rim: &Rim, (x, y): (usize, usize)) -> Self {
        let inside = |x, y| Some(rim.place.at(x, y));
        // Blocks above and to the left in this macroblock always come first.
        let above = if y > 0 { inside(x, y - 1) } else { rim.above.map(|at| at + x) };
        let above_right = match (y > 0, x + N < 16) {
            (false, true) => rim.above.map(|at| at + x + N),
            (false, false) => rim.above_right,
            (true, true) if luma_4x4_index(x + N, y - 1) < luma_4x4_index(x, y) => {
                inside(x + N, y - 1)
            }
            (true, _) => None,
        };
        let corner = match (x > 0, y > 0) {
            (true, true) => inside(x - 1, y - 1),
            (true, false) => rim.above.map(|at| at + x - 1),
            (false, true) => rim.beside(y - 1, 1).then(|| rim.left[y - 1]),
            (false, false) => rim.corner,
        };
        let has_left = x > 0 || rim.beside(y, N);
        let mut row = [0; 27];
        // One further on because of the copy at the end.
        let (left, after) = row.split_at_mut(1 + N);
        if has_left {
            for (i, sample) in left[1..].iter_mut().rev().enumerate() {
                let at = if x > 0 { rim.place.at(x - 1, y + i) } else { rim.left[y + i] };
                *sample = samples[at].into();
            }
            left[0] = left[1];
        }
        let (first, top) = after.split_first_mut().expect("the corner");
        if let Some(at) = corner {
            *first = samples[at].into();
        }
        if let Some(at) = above {
            let (near, far) = top[..2 * N + 1].split_at_mut(N);
            for (to, &sample) in near.iter_mut().zip(&samples[at..at + N]) {
                *to = sample.into();
            }
            match above_right {
                Some(at) => {
                    for (to, &sample) in far.iter_mut().zip(&samples[at..at + N]) {
                        *to = sample.into();
                    }
                    far[N] = far[N - 1];
                }
                // 8.3.1.2: the last one stands for those further on.
                None => far.fill(near[N - 1]),
            }
        }
        Self {
            row,
            has_left,
            has_corner: corner.is_some(),
            has_above: above.is_some(),
        }
    }

    /// 8.3.2.2.1, which 8x8 blocks do before they predict.
    #[inline(always)]
    fn smoothed(mut self) -> Self {
        const N: usize = 8;
        const CORNER: usize = N + 1;
        let row = &mut self.row;
        let first_left = row[CORNER - 1];
        // A sample next to one that is missing counts it twice.
        if self.has_corner {
            if !self.has_left {
                row[CORNER - 1] = row[CORNER];
            }
            if !self.has_above {
                row[CORNER + 1] = row[CORNER];
            }
        } else if self.has_above {
            row[CORNER] = row[CORNER + 1];
        }
        let mut out = means_of_three(row);
        if self.has_left && !self.has_corner {
            out[CORNER - 1] = (3 * first_left + row[CORNER - 2] + 2) >> 2;
        }
        out[0] = out[1];
        out[26] = out[25];
        self.row = out;
        self
    }
}

/// The mean of each and the one after it.
#[inline(always)]
fn means_of_two(row: &[i32; 27]) -> [i32; 27] {
    let mut means = [0; 27];
    for i in 0..26 {
        means[i] = (row[i] + row[i + 1] + 1) >> 1;
    }
    means
}

/// The mean of each, twice, and both beside it.
#[inline(always)]
fn means_of_three(row: &[i32; 27]) -> [i32; 27] {
    let mut means = [0; 27];
    for i in 1..26 {
        means[i] = (row[i - 1] + 2 * row[i] + row[i + 1] + 2) >> 2;
    }
    means
}

/// Predicts a 4x4 or 8x8 block. `false` if samples are missing that the mode
/// needs.
#[inline]
pub fn predict_nxn<const N: usize>(
    samples: &mut [u16],
    rim: &Rim,
    (x, y): (usize, usize),
    mode: IntraNxNMode,
    grey: u16,
) -> bool {
    use IntraNxNMode::*;
    let mut around = Around::new::<N>(samples, rim, (x, y));
    if N == 8 {
        around = around.smoothed();
    }
    let Around { row, has_left, has_corner, has_above } = &around;
    let possible = match mode {
        Dc => true,
        Vertical | DiagonalDownLeft | VerticalLeft => *has_above,
        Horizontal | HorizontalUp => *has_left,
        DiagonalDownRight | VerticalRight | HorizontalDown => *has_above && *has_left && *has_corner,
    };
    if !possible {
        return false;
    }
    // Where the corner is, and the first sample above.
    let corner = N + 1;
    let top = corner + 1;
    let mut out = [[0; N]; N];
    match mode {
        Vertical => out = [std::array::from_fn(|i| row[top + i]); N],
        Horizontal => out = std::array::from_fn(|y| [row[corner - 1 - y]; N]),
        Dc => {
            let above: i32 = row[top..top + N].iter().sum();
            let left: i32 = row[1..=N].iter().sum();
            let n = N as i32;
            let mean = match (has_above, has_left) {
                (true, true) => (above + left + n) / (2 * n),
                (true, false) => (above + n / 2) / n,
                (false, true) => (left + n / 2) / n,
                (false, false) => grey.into(),
            };
            out = [[mean; N]; N];
        }
        DiagonalDownLeft => {
            let threes = means_of_three(row);
            for (y, line) in out.iter_mut().enumerate() {
                line.copy_from_slice(&threes[top + 1 + y..][..N]);
            }
        }
        DiagonalDownRight => {
            let threes = means_of_three(row);
            for (y, line) in out.iter_mut().enumerate() {
                line.copy_from_slice(&threes[corner - y..][..N]);
            }
        }
        VerticalRight => {
            let (twos, threes) = (means_of_two(row), means_of_three(row));
            out[0].copy_from_slice(&twos[corner..][..N]);
            out[1].copy_from_slice(&threes[corner..][..N]);
            for y in 2..N {
                let before = out[y - 2];
                out[y][1..].copy_from_slice(&before[..N - 1]);
                out[y][0] = threes[corner + 1 - y];
            }
        }
        HorizontalDown => {
            let (twos, threes) = (means_of_two(row), means_of_three(row));
            // One line after the other from the lowest one up, each two samples
            // further on.
            let mut all = [0; 24];
            for i in 0..N {
                all[2 * i] = twos[1 + i];
                all[2 * i + 1] = threes[2 + i];
            }
            all[2 * N..3 * N - 2].copy_from_slice(&threes[corner + 1..][..N - 2]);
            for (y, line) in out.iter_mut().enumerate() {
                line.copy_from_slice(&all[2 * (N - 1 - y)..][..N]);
            }
        }
        VerticalLeft => {
            let (twos, threes) = (means_of_two(row), means_of_three(row));
            for (y, line) in out.iter_mut().enumerate() {
                line.copy_from_slice(match y % 2 {
                    0 => &twos[top + y / 2..][..N],
                    _ => &threes[top + 1 + y / 2..][..N],
                });
            }
        }
        HorizontalUp => {
            // The last sample to the left stands for all below it.
            let left = |y: usize| row[corner - 1 - y.min(N - 1)];
            let mut all = [left(N - 1); 24];
            for y in 0..N {
                all[2 * y] = (left(y) + left(y + 1) + 1) >> 1;
                all[2 * y + 1] = (left(y) + 2 * left(y + 1) + left(y + 2) + 2) >> 2;
            }
            for (y, line) in out.iter_mut().enumerate() {
                line.copy_from_slice(&all[2 * y..][..N]);
            }
        }
    }
    for (line, values) in out.iter().enumerate() {
        let at = rim.place.at(x, y + line);
        for (sample, &value) in samples[at..at + N].iter_mut().zip(values) {
            *sample = value as u16;
        }
    }
    true
}

/// Predicts a whole plane of a macroblock, `columns` by `lines` samples, from
/// one of the modes that luma and chroma have in common. `false` if samples are
/// missing that the mode needs.
fn predict_whole(
    samples: &mut [u16],
    rim: &Rim,
    (columns, lines): (usize, usize),
    mode: Intra16x16Mode,
    [grey, most]: [i32; 2],
) -> bool {
    let has_left = rim.beside(0, lines);
    let mut above = [0; 16];
    if let Some(at) = rim.above {
        above[..columns].copy_from_slice(&samples[at..at + columns]);
    }
    let above = &above[..columns];
    let mut left = [0u16; 16];
    if has_left {
        for (to, &at) in left.iter_mut().zip(&rim.left[..lines]) {
            *to = samples[at];
        }
    }
    let left = &left[..lines];
    let mut line = |y: usize, fill: &mut dyn FnMut(&mut [u16])| {
        fill(&mut samples[rim.place.at(0, y)..][..columns]);
    };
    match mode {
        Intra16x16Mode::Vertical => {
            if rim.above.is_none() {
                return false;
            }
            (0..lines).for_each(|y| line(y, &mut |row| row.copy_from_slice(above)));
        }
        Intra16x16Mode::Horizontal => {
            if !has_left {
                return false;
            }
            (0..lines).for_each(|y| line(y, &mut |row| row.fill(left[y])));
        }
        Intra16x16Mode::Dc => {
            let sum = |samples: &[u16]| samples.iter().map(|&sample| i32::from(sample)).sum::<i32>();
            let mean = match (rim.above.is_some(), has_left) {
                (true, true) => (sum(above) + sum(left) + 16) >> 5,
                (true, false) => (sum(above) + 8) >> 4,
                (false, true) => (sum(left) + 8) >> 4,
                (false, false) => grey,
            };
            (0..lines).for_each(|y| line(y, &mut |row| row.fill(mean as u16)));
        }
        Intra16x16Mode::Plane => {
            let (Some(corner), true, true) = (rim.corner, rim.above.is_some(), has_left) else {
                return false;
            };
            // 8.3.3.4 and 8.3.4.4 differ only in the sizes.
            let corner = samples[corner];
            let slope = |edge: &[u16]| {
                let half = edge.len() / 2;
                let at = |i: usize| i32::from(if i == 0 { corner } else { edge[i - 1] });
                let sum: i32 = (1..=half).map(|i| i as i32 * (at(half + i) - at(half - i))).sum();
                let factor = if edge.len() == 16 { 5 } else { 34 };
                (factor * sum + 32) >> 6
            };
            let (across, down) = (slope(above), slope(left));
            let first = 16 * (i32::from(left[lines - 1]) + i32::from(above[columns - 1])) + 16
                - across * (columns as i32 / 2 - 1)
                - down * (lines as i32 / 2 - 1);
            for y in 0..lines {
                let first = first + down * y as i32;
                let row = &mut samples[rim.place.at(0, y)..][..columns];
                for (x, sample) in row.iter_mut().enumerate() {
                    *sample = ((first + across * x as i32) >> 5).clamp(0, most) as u16;
                }
            }
        }
    }
    true
}

/// Predicts a macroblock of a plane that is coded like luma as a whole.
pub fn predict_16x16(samples: &mut [u16], rim: &Rim, mode: Intra16x16Mode, limits: [i32; 2]) -> bool {
    predict_whole(samples, rim, (16, 16), mode, limits)
}

/// Predicts a macroblock of a chroma plane of 4:2:0 or 4:2:2 video.
pub fn predict_chroma(
    samples: &mut [u16],
    rim: &Rim,
    lines: usize,
    mode: IntraChromaMode,
    limits: [i32; 2],
) -> bool {
    let whole = match mode {
        IntraChromaMode::Horizontal => Intra16x16Mode::Horizontal,
        IntraChromaMode::Vertical => Intra16x16Mode::Vertical,
        IntraChromaMode::Plane => Intra16x16Mode::Plane,
        IntraChromaMode::Dc => {
            for y in (0..lines).step_by(4) {
                for x in [0, 4] {
                    predict_chroma_dc(samples, rim, (x, y), limits[0]);
                }
            }
            return true;
        }
    };
    predict_whole(samples, rim, (8, lines), whole, limits)
}

/// 8.3.4.1 to 8.3.4.3: each 4x4 block has a mean of its own.
fn predict_chroma_dc(samples: &mut [u16], rim: &Rim, (x, y): (usize, usize), grey: i32) {
    let above = rim.above.map(|at| {
        samples[at + x..][..4].iter().map(|&sample| i32::from(sample)).sum::<i32>()
    });
    let left = rim.beside(y, 4).then(|| {
        rim.left[y..y + 4].iter().map(|&at| i32::from(samples[at])).sum::<i32>()
    });
    // Blocks at one edge only prefer the samples there.
    let (above, left) = match (x > 0, y > 0) {
        (true, false) => (above, left.filter(|_| above.is_none())),
        (false, true) => (above.filter(|_| left.is_none()), left),
        _ => (above, left),
    };
    let mean = match (above, left) {
        (Some(above), Some(left)) => (above + left + 4) >> 3,
        (Some(sum), None) | (None, Some(sum)) => (sum + 2) >> 2,
        (None, None) => grey,
    };
    for line in y..y + 4 {
        samples[rim.place.at(x, line)..][..4].fill(mean as u16);
    }
}
