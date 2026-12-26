//! Whole pictures out of interlaced ones.
//!
//! An interlaced picture holds two moments: one in the even rows and one in the
//! odd rows. For each moment only half of the rows are there. Where nothing
//! moves the others are taken from the moments before and after it, and are as
//! sharp as ever. Where something moves they are made from the rows above and
//! below, along the edges of what is seen there. The rule between the two is
//! that a new sample may be as far from the neighbours in time as the picture
//! has changed around it, and no further.

use super::format::Picture;
use super::tone::check_planar;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// Which of the moments in a picture to show, and which rows hold it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    /// Whether it is in the rows 0, 2, 4 and so on.
    pub is_top: bool,
    /// Whether it is the later one of the picture.
    pub is_second: bool,
}

/// The picture as it was at the moment of `field`. `before` and `after` are its
/// neighbours, or the picture itself at the ends of a film.
pub fn deinterlace(
    [before, picture, after]: [&Picture; 3],
    field: Field,
) -> Result<Picture> {
    for picture in [before, picture, after] {
        check_planar(picture)?;
    }
    let alike = |other: &Picture| {
        (other.format, other.width, other.height) == (picture.format, picture.width, picture.height)
    };
    if !alike(before) || !alike(after) {
        return Err(Error::Spec("the pictures of a film have to be of the same size".into()));
    }
    let mut made = Picture::new(picture.format, picture.width, picture.height)?;
    // The other rows show the moments half a picture before and after this one.
    let (earlier, later) = if field.is_second { (picture, after) } else { (before, picture) };
    for plane in 0..picture.planes.len() {
        let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
        let own = usize::from(!field.is_top);
        let mut pads = [vec![0; width + 2 * PAD], vec![0; width + 2 * PAD]];
        for (y, to) in made.planes[plane].chunks_mut(width).enumerate() {
            if y % 2 == own || height < 2 {
                to.copy_from_slice(picture.row(plane, y));
                continue;
            }
            // The nearest rows of the same moment, seen in a mirror at the ends.
            let near = |distance: isize| {
                let at = y as isize + distance;
                let last = height as isize - 1;
                let at = if at < 0 { -at } else { at };
                let at = if at > last { 2 * last - at } else { at };
                let at = at.clamp(0, last) as usize;
                if at % 2 == own { at } else { at ^ 1 }
            };
            let around = [near(-3), near(-1), near(1), near(3)];
            let around = around.map(|y| if y < height { y } else { own });
            let other = |distance: isize| {
                let at = y as isize + distance;
                if (0..height as isize).contains(&at) { at as usize } else { y }
            };
            for (pad, y) in pads.iter_mut().zip(&around[1..3]) {
                let row = picture.row(plane, *y);
                pad[..PAD].fill(row[0]);
                pad[PAD..PAD + width].copy_from_slice(row);
                pad[PAD + width..].fill(row[width - 1]);
            }
            Between {
                to,
                far: [picture.row(plane, around[0]), picture.row(plane, around[3])],
                near: [&pads[0], &pads[1]],
                before: [before.row(plane, around[1]), before.row(plane, around[2])],
                after: [after.row(plane, around[1]), after.row(plane, around[2])],
                earlier: [-2, 0, 2].map(|d| earlier.row(plane, other(d))),
                later: [-2, 0, 2].map(|d| later.row(plane, other(d))),
            }
            .make();
        }
    }
    Ok(made)
}

/// More samples at both ends of a row, to look one or two to the side.
const PAD: usize = 2;
/// How much better the rows have to match along an edge than straight down.
/// Three samples are compared, so this is a lot, and only clear edges pass.
const EDGE: i16 = 96;
/// Where a picture has changed as much as this, its neighbours in time are of
/// little use.
const FAST: i16 = 63;
const BLOCK: usize = 32;

/// A row that lacks in the moment that is asked for, from the rows around it.
struct Between<'a> {
    to: &'a mut [u8],
    /// The rows of this moment three above and three below.
    far: [&'a [u8]; 2],
    /// Those directly above and below, with [`PAD`] more at each end.
    near: [&'a [u8]; 2],
    /// Those two in the pictures before and after.
    before: [&'a [u8]; 2],
    after: [&'a [u8]; 2],
    /// Two above, this one and two below, half a picture before and after.
    earlier: [&'a [u8]; 3],
    later: [&'a [u8]; 3],
}

impl Between<'_> {
    /// All samples, of which there may be any number.
    fn make(self) {
        let width = self.to.len();
        let whole = width / BLOCK * BLOCK;
        let (to, last) = self.to.split_at_mut(whole);
        // What is left goes through the same steps with more samples behind it.
        let more = |row: &[u8]| {
            let mut block = [0; BLOCK + 2 * PAD];
            for (n, to) in block.iter_mut().enumerate() {
                *to = row[(whole + n).min(row.len() - 1)];
            }
            block
        };
        let far = self.far.map(more);
        let near = self.near.map(more);
        let (before, after) = (self.before.map(more), self.after.map(more));
        let (earlier, later) = (self.earlier.map(more), self.later.map(more));
        avx2::run(Between { to, ..self });
        if !last.is_empty() {
            let mut made = [0; BLOCK];
            avx2::run(Between {
                to: &mut made,
                far: far.each_ref().map(|row| &row[..]),
                near: near.each_ref().map(|row| &row[..]),
                before: before.each_ref().map(|row| &row[..]),
                after: after.each_ref().map(|row| &row[..]),
                earlier: earlier.each_ref().map(|row| &row[..]),
                later: later.each_ref().map(|row| &row[..]),
            });
            last.copy_from_slice(&made[..last.len()]);
        }
    }
}

type Block = [i16; BLOCK];

/// The samples of a row from `at` on. There are none behind its end.
#[inline(always)]
fn load(row: &[u8], at: usize) -> Block {
    let mut block = [0; BLOCK];
    if let Some(from) = row.get(at..).and_then(|row| row.first_chunk::<BLOCK>()) {
        for x in 0..BLOCK {
            block[x] = i16::from(from[x]);
        }
    }
    block
}

/// How different two rows are around each sample, when they are moved apart by
/// `lean` to each side.
#[inline(always)]
fn unlike(above: &[u8], below: &[u8], at: usize, lean: isize) -> Block {
    let mut sums = [0; BLOCK];
    for beside in -1..=1 {
        let place = PAD as isize + beside;
        let above = load(above, at.wrapping_add_signed(place + lean));
        let below = load(below, at.wrapping_add_signed(place - lean));
        for x in 0..BLOCK {
            sums[x] += (above[x] - below[x]).abs();
        }
    }
    sums
}

impl Kernel for Between<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Between { to, far, near: [near_above, near_below], before, after, earlier, later } = self;
        for (n, to) in to.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let at = n * BLOCK;
            let above = load(near_above, at + PAD);
            let below = load(near_below, at + PAD);
            // Their sum straight down, or along an edge that goes to one side.
            // An edge only counts when it is a clear one.
            let mut near = [0; BLOCK];
            let mut least = unlike(near_above, near_below, at, 0);
            for x in 0..BLOCK {
                near[x] = above[x] + below[x];
                least[x] -= EDGE;
            }
            for lean in [-1, 1] {
                let unlike = unlike(near_above, near_below, at, lean);
                let above = load(near_above, at.wrapping_add_signed(PAD as isize + lean));
                let below = load(near_below, at.wrapping_add_signed(PAD as isize - lean));
                for x in 0..BLOCK {
                    let is_better = unlike[x] < least[x];
                    near[x] = if is_better { above[x] + below[x] } else { near[x] };
                    least[x] = if is_better { unlike[x] } else { least[x] };
                }
            }

            // How much the same rows have changed: here, and next to it.
            let (before_above, before_below) = (load(before[0], at), load(before[1], at));
            let (after_above, after_below) = (load(after[0], at), load(after[1], at));
            let (now, then) = (load(earlier[1], at), load(later[1], at));
            let mut change = [0; BLOCK];
            for x in 0..BLOCK {
                let past = (before_above[x] - above[x]).abs() + (before_below[x] - below[x]).abs();
                let next = (after_above[x] - above[x]).abs() + (after_below[x] - below[x]).abs();
                change[x] = (now[x] - then[x]).abs().max(past).max(next) >> 1;
            }
            // The rows of other moments may not fit between those of this one.
            // That is a comb if anything has changed at all, and fine detail in a
            // picture that stands still.
            let (now_above, then_above) = (load(earlier[0], at), load(later[0], at));
            let (now_below, then_below) = (load(earlier[2], at), load(later[2], at));
            let mut still = [0; BLOCK];
            for x in 0..BLOCK {
                still[x] = (now[x] + then[x] + 1) >> 1;
                let up = ((now_above[x] + then_above[x]) >> 1) - above[x];
                let down = ((now_below[x] + then_below[x]) >> 1) - below[x];
                let (a, b) = (still[x] - above[x], still[x] - below[x]);
                let high = a.max(b).max(up.min(down));
                let low = a.min(b).min(up.max(down));
                change[x] = change[x].max(low.max(-high).min(change[x] << 3));
            }

            // Both weights were fitted to films, for small and for large
            // changes, and count in 32nds.
            let (far_above, far_below) = (load(far[0], at), load(far[1], at));
            for x in 0..BLOCK {
                let far = far_above[x] + far_below[x];
                let sides = now_above[x] + then_above[x] + now_below[x] + then_below[x];
                let here = now[x] + then[x];
                let slow = 8 * near[x] + 4 * far + 12 * here - 4 * sides;
                let fast = 18 * near[x] - 2 * far + 2 * here - sides;
                let part = change[x].min(FAST) << 9;
                let between = slow + ((i32::from(2 * (fast - slow)) * i32::from(part)) >> 16) as i16;
                let sharp = (between + 16) >> 5;
                let made = sharp.max(still[x] - change[x]).min(still[x] + change[x]);
                to[x] = made.clamp(0, 255) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::PixelFormat;
    use super::*;

    /// A picture of a pattern that has moved by `moved`.
    fn seen(moved: usize) -> Picture {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 72, 46).unwrap();
        for plane in 0..3 {
            let (width, _) = PixelFormat::Yuv420p.plane_size(plane, 72, 46);
            for (at, sample) in picture.planes[plane].iter_mut().enumerate() {
                let (x, y) = (at % width + moved, at / width);
                *sample = ((x / 5 * 40 + y * 90) % 256) as u8;
            }
        }
        picture
    }

    /// The even rows of one picture and the odd ones of another.
    fn woven(top: &Picture, bottom: &Picture) -> Picture {
        let mut picture = top.clone();
        for plane in 0..3 {
            let stride = picture.strides[plane];
            for (y, row) in picture.planes[plane].chunks_mut(stride).enumerate() {
                if y % 2 == 1 {
                    row.copy_from_slice(bottom.row(plane, y));
                }
            }
        }
        picture
    }

    #[test]
    fn still_pictures_stay_as_sharp_as_they_are() {
        let picture = seen(0);
        for (is_top, is_second) in [(true, false), (false, true), (false, false)] {
            let made = deinterlace([&picture; 3], Field { is_top, is_second }).unwrap();
            assert_eq!(made, picture);
        }
    }

    #[test]
    fn a_moment_never_shows_the_rows_of_another() {
        // Dark, and light from one moment on.
        let plain = |value: u8| {
            let mut picture = seen(0);
            picture.planes.iter_mut().for_each(|plane| plane.fill(value));
            picture
        };
        let (dark, light) = (plain(20), plain(200));
        let mixed = woven(&dark, &light);
        let of = |is_second: bool| {
            let field = Field { is_top: !is_second, is_second };
            deinterlace([&dark, &mixed, &light], field).unwrap()
        };
        assert_eq!(of(false), dark);
        assert_eq!(of(true), light);
    }

    #[test]
    fn rows_of_the_moment_are_kept_and_sizes_have_to_match() {
        let pictures = [0, 7, 11].map(|moved| woven(&seen(moved), &seen(moved + 3)));
        let [before, picture, after] = &pictures;
        let made = deinterlace([before, picture, after], Field { is_top: false, is_second: true });
        let made = made.unwrap();
        for y in (1..46).step_by(2) {
            assert_eq!(made.row(0, y), picture.row(0, y));
        }
        for (width, height) in [(1, 1), (2, 2), (3, 1), (33, 3)] {
            let small = Picture::new(PixelFormat::Yuv420p, width, height).unwrap();
            for is_top in [true, false] {
                let field = Field { is_top, is_second: false };
                assert_eq!(deinterlace([&small; 3], field).unwrap(), small);
            }
            assert!(deinterlace([before, &small, after], Field { is_top: true, is_second: true })
                .is_err());
        }
    }
}
