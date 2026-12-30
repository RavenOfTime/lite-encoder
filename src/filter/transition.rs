//! How one picture becomes another one, as `xfade` does it.
//!
//! Most transitions are a weight for every pixel, that goes from the first
//! picture to the second. Others take pixels from somewhere else.

use super::blend::alike;
use super::format::{Picture, PixelFormat};
use crate::avx2::{self, Kernel};
use crate::Result;

/// Names as in ffmpeg. The comments say what the second picture does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transition {
    Fade,
    /// Large steps are late, or early.
    FadeFast,
    FadeSlow,
    /// By way of black, white or without colours.
    FadeBlack,
    FadeWhite,
    FadeGrays,
    /// It comes in over the first one, which stays.
    Wipe(Side),
    /// From a corner.
    WipeCorner { from_left: bool, from_top: bool },
    /// It pushes the first one out.
    Slide(Side),
    /// It moves over the first one.
    Cover(Side),
    /// The first one moves away.
    Reveal(Side),
    /// As a wipe with a soft edge.
    Smooth(Side),
    /// In slices.
    Slice(Side),
    /// With the edge of a gust of wind.
    Wind(Side),
    CircleCrop,
    RectCrop,
    CircleOpen,
    CircleClose,
    /// From the middle to both sides, or the other way.
    Doors { is_wide: bool, opens: bool },
    Diagonal { from_left: bool, from_top: bool },
    Radial,
    Distance,
    Dissolve,
    Pixelize,
    Blur,
    /// The first one gets lower or narrower.
    Squeeze { is_wide: bool },
    ZoomIn,
}

/// Where something moves to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
    Up,
    Down,
}

use Side::*;
use Transition::*;

impl Transition {
    pub const NAMES: [(&'static str, Transition); 58] = [
        ("fade", Fade),
        ("wipeleft", Wipe(Left)),
        ("wiperight", Wipe(Right)),
        ("wipeup", Wipe(Up)),
        ("wipedown", Wipe(Down)),
        ("slideleft", Slide(Left)),
        ("slideright", Slide(Right)),
        ("slideup", Slide(Up)),
        ("slidedown", Slide(Down)),
        ("circlecrop", CircleCrop),
        ("rectcrop", RectCrop),
        ("distance", Distance),
        ("fadeblack", FadeBlack),
        ("fadewhite", FadeWhite),
        ("radial", Radial),
        ("smoothleft", Smooth(Left)),
        ("smoothright", Smooth(Right)),
        ("smoothup", Smooth(Up)),
        ("smoothdown", Smooth(Down)),
        ("circleopen", CircleOpen),
        ("circleclose", CircleClose),
        ("vertopen", Doors { is_wide: true, opens: true }),
        ("vertclose", Doors { is_wide: true, opens: false }),
        ("horzopen", Doors { is_wide: false, opens: true }),
        ("horzclose", Doors { is_wide: false, opens: false }),
        ("dissolve", Dissolve),
        ("pixelize", Pixelize),
        ("diagtl", Diagonal { from_left: true, from_top: true }),
        ("diagtr", Diagonal { from_left: false, from_top: true }),
        ("diagbl", Diagonal { from_left: true, from_top: false }),
        ("diagbr", Diagonal { from_left: false, from_top: false }),
        ("hlslice", Slice(Left)),
        ("hrslice", Slice(Right)),
        ("vuslice", Slice(Up)),
        ("vdslice", Slice(Down)),
        ("hblur", Blur),
        ("fadegrays", FadeGrays),
        ("wipetl", WipeCorner { from_left: true, from_top: true }),
        ("wipetr", WipeCorner { from_left: false, from_top: true }),
        ("wipebl", WipeCorner { from_left: true, from_top: false }),
        ("wipebr", WipeCorner { from_left: false, from_top: false }),
        ("squeezeh", Squeeze { is_wide: false }),
        ("squeezev", Squeeze { is_wide: true }),
        ("zoomin", ZoomIn),
        ("fadefast", FadeFast),
        ("fadeslow", FadeSlow),
        ("hlwind", Wind(Left)),
        ("hrwind", Wind(Right)),
        ("vuwind", Wind(Up)),
        ("vdwind", Wind(Down)),
        ("coverleft", Cover(Left)),
        ("coverright", Cover(Right)),
        ("coverup", Cover(Up)),
        ("coverdown", Cover(Down)),
        ("revealleft", Reveal(Left)),
        ("revealright", Reveal(Right)),
        ("revealup", Reveal(Up)),
        ("revealdown", Reveal(Down)),
    ];
}

/// From 0 at `start` to 1 at `end`, soft at both.
#[inline(always)]
fn smooth(start: f32, end: f32, at: f32) -> f32 {
    let t = ((at - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `share` of `a`, and `b` for the rest.
#[inline(always)]
fn mix(a: f32, b: f32, share: f32) -> f32 {
    a * share + b * (1.0 - share)
}

/// The whole steps of a value. What two equal samples give has to stay that.
#[inline(always)]
fn whole(value: f32) -> u8 {
    (value + 0.002) as u8
}

/// A number from 0 to 1 that is another one at every place.
#[inline(always)]
fn chance(x: f32, y: f32) -> f32 {
    let whole = (x * 12.9898 + y * 78.233).sin() * 43758.547;
    whole - whole.floor()
}

/// One plane of a picture.
#[derive(Clone, Copy)]
struct Plane<'a> {
    samples: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> Plane<'a> {
    fn new(picture: &'a Picture, plane: usize) -> Self {
        let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
        Plane { samples: &picture.planes[plane], stride: picture.strides[plane], width, height }
    }

    fn row(&self, y: usize) -> &'a [u8] {
        &self.samples[y * self.stride..][..self.width]
    }
}

/// Mixes two rows by what `share` says of each pixel for the first one.
struct Weighted<'a, F> {
    out: &'a mut [u8],
    from: &'a [u8],
    to: &'a [u8],
    share: F,
}

impl<F: Fn(f32, f32, f32) -> f32> Kernel for Weighted<'_, F> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Weighted { out, from, to, share } = self;
        for (x, ((out, from), to)) in out.iter_mut().zip(from).zip(to).enumerate() {
            let (from, to) = (f32::from(*from), f32::from(*to));
            *out = whole(mix(from, to, share(x as f32, from, to)));
        }
    }
}

/// The means of a window behind each sample, which ends with the row.
fn blurred(row: &[u8], size: usize, out: &mut [f32]) {
    let mut sum: u32 = row[..size.min(row.len())].iter().map(|own| u32::from(*own)).sum();
    for (x, out) in out.iter_mut().enumerate() {
        *out = sum as f32 / size.min(row.len() - x) as f32;
        sum -= u32::from(row[x]);
        sum += row.get(x + size).map_or(0, |own| u32::from(*own));
    }
}

/// What is between two pictures when `left` of the time is still to come, from
/// 1 to 0.
pub fn transition(kind: Transition, from: &Picture, to: &Picture, left: f32) -> Result<Picture> {
    alike(from, to)?;
    let mut made = Picture::new(from.format, from.width, from.height)?;
    let is_rgb = from.format == PixelFormat::Gbrp;
    for plane in 0..made.planes.len() {
        let both = (Plane::new(from, plane), Plane::new(to, plane));
        let is_chroma = plane > 0 && !is_rgb;
        // How many pixels of the first plane one of this plane stands for.
        let scale = (from.width as usize).div_ceil(both.0.width.max(1));
        let place = Place { is_chroma, scale, left };
        let stride = made.strides[plane];
        for (y, out) in made.planes[plane].chunks_mut(stride).take(both.0.height).enumerate() {
            let out = &mut out[..both.0.width];
            if matches!(kind, Distance | FadeGrays) {
                mixed(kind, (from, to), (plane, y), place, out);
            } else {
                line(kind, both, y, place, out);
            }
        }
    }
    Ok(made)
}

#[derive(Clone, Copy)]
struct Place {
    is_chroma: bool,
    scale: usize,
    left: f32,
}

/// The transitions that look at all planes of a pixel at once.
fn mixed(kind: Transition, (from, to): (&Picture, &Picture), (plane, y): (usize, usize), place: Place, out: &mut [u8]) {
    let left = place.left;
    let all: Vec<_> =
        (0..from.planes.len()).map(|plane| (Plane::new(from, plane), Plane::new(to, plane))).collect();
    // A sample of any plane that belongs to a pixel of this one.
    let at = |of: &Plane, x: usize| {
        let place = |own: usize, size: usize, other: usize| (own * other / size).min(other - 1);
        let own = &all[plane].0;
        f32::from(of.row(place(y, own.height, of.height))[place(x, own.width, of.width)])
    };
    let is_rgb = from.format == PixelFormat::Gbrp;
    for (x, out) in out.iter_mut().enumerate() {
        let (a, b) = (at(&all[plane].0, x), at(&all[plane].1, x));
        *out = if kind == Distance {
            let far = all.iter().map(|(from, to)| ((at(from, x) - at(to, x)) / 255.0).powi(2));
            if far.sum::<f32>().sqrt() <= left { whole(mix(a, b, left)) } else { b as u8 }
        } else {
            let grey = |own: f32, first: bool| match (is_rgb, place.is_chroma) {
                (true, _) => {
                    let part = |both: &(Plane, Plane)| at(if first { &both.0 } else { &both.1 }, x);
                    (all.iter().map(part).sum::<f32>() / 3.0).floor()
                }
                (_, true) => 128.0,
                _ => own,
            };
            let first = mix(a, grey(a, true), smooth(0.8, 1.0, left));
            whole(mix(first, mix(grey(b, false), b, smooth(0.2, 1.0, left)), left))
        };
    }
}

/// One row of one plane.
fn line(kind: Transition, (from, to): (Plane, Plane), y: usize, place: Place, out: &mut [u8]) {
    let Place { is_chroma, scale, left } = place;
    let (width, height) = (from.width, from.height);
    let (wide, high) = (width as f32, height as f32);
    let (a, b) = (from.row(y), to.row(y));
    let (gone, row) = (1.0 - left, y as f32);
    // How far from the middle, both as a part of the half.
    let aside = move |x: f32| (x - wide / 2.0) / (wide / 2.0);
    let off = (row - high / 2.0) / (high / 2.0);
    let corner = (wide / 2.0).hypot(high / 2.0);
    let far = move |x: f32| (x - wide / 2.0).hypot(row - high / 2.0);
    // The share of the first picture by a number that goes from 0 to 1.
    macro_rules! weigh {
        ($share:expr) => { avx2::run(Weighted { out, from: a, to: b, share: $share }) };
    }
    macro_rules! weigh_down {
        ($at:expr) => {{
            let at = $at;
            weigh!(move |x, _, _| 1.0 - smooth(0.0, 1.0, at(x)))
        }};
    }
    match kind {
        Fade => weigh!(move |_, _, _| left),
        FadeFast => weigh!(move |_, a: f32, b: f32| {
            left.powf(1.0 + (1.0 + (a - b).abs() / 255.0).ln())
        }),
        FadeSlow => weigh!(move |_, a: f32, b: f32| {
            left.powf(1.0 + (2.0 - (a - b).abs() / 255.0).ln())
        }),
        FadeBlack | FadeWhite => {
            let flat = match (is_chroma, kind) {
                (true, _) => 128.0,
                (_, FadeWhite) => 255.0,
                _ => 0.0,
            };
            let (first, second) = (smooth(0.8, 1.0, left), smooth(0.2, 1.0, left));
            for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
                let first = mix(f32::from(*a), flat, first);
                *out = whole(mix(first, mix(flat, f32::from(*b), second), left));
            }
        }
        Wipe(Left) => beside(out, a, (wide * left) as usize + 1, b),
        Wipe(Right) => beside(out, b, (wide * gone) as usize + 1, a),
        Wipe(Up) => out.copy_from_slice(if y > (high * left) as usize { b } else { a }),
        Wipe(Down) => out.copy_from_slice(if y > (high * gone) as usize { a } else { b }),
        WipeCorner { from_left, from_top } => {
            let is_in = if from_top { row <= high * left } else { row > high * gone };
            match (is_in, from_left) {
                (false, _) => out.copy_from_slice(b),
                (_, true) => beside(out, a, (wide * left) as usize + 1, b),
                (_, false) => beside(out, b, (wide * gone) as usize + 1, a),
            }
        }
        Slide(side) | Cover(side) | Reveal(side) => {
            let (first_moves, second_moves) =
                (!matches!(kind, Cover(_)), !matches!(kind, Reveal(_)));
            let is_across = matches!(side, Left | Right);
            let size = if is_across { width } else { height };
            // So much of the first picture is still there.
            let stays = ((left * size as f32) as usize).min(size);
            let comes = size - stays;
            // Where the part of each starts that is seen: moving away to the
            // left or up, the first one shows its end.
            let is_back = matches!(side, Left | Up);
            let first = if first_moves == is_back { comes } else { 0 };
            let second = if second_moves == is_back { 0 } else { stays };
            if is_across {
                let (first, second) = (&a[first..][..stays], &b[second..][..comes]);
                let (near, far) = out.split_at_mut(if is_back { stays } else { comes });
                near.copy_from_slice(if is_back { first } else { second });
                far.copy_from_slice(if is_back { second } else { first });
            } else {
                let is_first = if is_back { y < stays } else { y >= comes };
                out.copy_from_slice(match (is_first, is_back) {
                    (true, true) => from.row(first + y),
                    (true, false) => from.row(first + y - comes),
                    (false, true) => to.row(second + y - stays),
                    (false, false) => to.row(second + y),
                });
            }
        }
        Smooth(Left) => weigh_down!(move |x| 1.0 + x / wide - left * 2.0),
        Smooth(Right) => weigh_down!(move |x| 1.0 + (wide - 1.0 - x) / wide - left * 2.0),
        Smooth(Up) => weigh_down!(move |_| 1.0 + row / high - left * 2.0),
        Smooth(Down) => weigh_down!(move |_| 1.0 + (high - 1.0 - row) / high - left * 2.0),
        Doors { is_wide, opens } => {
            let aside = move |x| if is_wide { aside(x).abs() } else { off.abs() };
            match opens {
                true => weigh_down!(move |x| 2.0 - aside(x) - left * 2.0),
                false => weigh_down!(move |x| 1.0 + aside(x) - left * 2.0),
            }
        }
        Diagonal { from_left, from_top } => {
            let down = if from_top { row } else { high - 1.0 - row } / high;
            match from_left {
                true => weigh_down!(move |x| 1.0 + x / wide * down - left * 2.0),
                false => weigh_down!(move |x| 1.0 + (wide - 1.0 - x) / wide * down - left * 2.0),
            }
        }
        CircleOpen => weigh!(move |x, _, _| {
            smooth(0.0, 1.0, far(x) / corner + (left - 0.5) * 3.0)
        }),
        CircleClose => weigh_down!(move |x| far(x) / corner + (0.5 - left) * 3.0),
        Radial => {
            let turned = (left - 0.5) * std::f32::consts::PI * 2.5;
            let (middle, down) = ((width / 2) as f32, row - (height / 2) as f32);
            weigh_down!(move |x: f32| (x - middle).atan2(down) - turned)
        }
        Wind(side) => {
            let scale = scale as f32;
            let own = chance(0.0, row * scale);
            let share = move |at: f32, own: f32| {
                1.0 - smooth(0.0, -0.2, at * 0.8 + 0.2 * own - gone * 1.2)
            };
            match side {
                Left => weigh!(move |x, _, _| share(1.0 - x / wide, own)),
                Right => weigh!(move |x, _, _| share(x / wide, own)),
                Up => weigh!(move |x, _, _| share(1.0 - row / high, chance(x * scale, 0.0))),
                Down => weigh!(move |x, _, _| share(row / high, chance(x * scale, 0.0))),
            }
        }
        Slice(side) => choose(out, a, b, move |x| {
            let at = match side {
                Left => x / wide,
                Right => (wide - 1.0 - x) / wide,
                Up => row / high,
                Down => (high - 1.0 - row) / high,
            };
            let share = smooth(-0.5, 0.0, at - left * 1.5);
            let part = at * 10.0;
            share <= 0.0 || share <= part - part.floor()
        }),
        Dissolve => {
            let scale = scale as f32;
            let down = row * scale;
            choose(out, a, b, move |x| chance(x * scale, down) * 2.0 + left * 2.0 - 1.5 >= 0.5);
        }
        CircleCrop | RectCrop => {
            let near = (left - 0.5).abs();
            let round = (2.0 * near).powi(3) * corner;
            let (wide, high) = ((near * wide) as usize, (near * high) as usize);
            let shown = if left >= 0.5 { a } else { b };
            let is_shown = move |x: usize| match kind {
                CircleCrop => far(x as f32) <= round,
                _ => x.abs_diff(width / 2) < wide && y.abs_diff(height / 2) < high,
            };
            let flat = if is_chroma { 128 } else { 0 };
            for (x, (out, shown)) in out.iter_mut().zip(shown).enumerate() {
                *out = if is_shown(x) { *shown } else { flat };
            }
        }
        Pixelize => {
            // Fields that grow up to the middle of the time.
            let size = (left.min(gone) * 50.0).ceil() / 50.0;
            let size = 2.0 * size * width.min(height) as f32 / 20.0;
            let middle = |at: usize, end: usize| match size > 0.0 {
                true => (((at as f32 / size).floor() + 0.5) * size).min((end - 1) as f32) as usize,
                false => at,
            };
            let (a, b) = (from.row(middle(y, height)), to.row(middle(y, height)));
            for (x, out) in out.iter_mut().enumerate() {
                let x = middle(x, width);
                *out = whole(mix(f32::from(a[x]), f32::from(b[x]), left));
            }
        }
        Blur => {
            let near = if left <= 0.5 { left * 2.0 } else { gone * 2.0 };
            let size = 1 + ((width / 2) as f32 * near) as usize;
            let (mut first, mut second) = (vec![0.0; width], vec![0.0; width]);
            blurred(a, size, &mut first);
            blurred(b, size, &mut second);
            for ((out, a), b) in out.iter_mut().zip(first).zip(second) {
                *out = whole(mix(a, b, left));
            }
        }
        Squeeze { is_wide } => {
            // Where in the first picture a place is, or nowhere.
            let place = |at: usize, size: usize| {
                let own = 0.5 + (at as f32 / size as f32 - 0.5) / left;
                let is_in = left > 0.0 && (0.0..=1.0).contains(&own);
                is_in.then(|| (own * (size - 1) as f32).round_ties_even() as usize)
            };
            if is_wide {
                for (x, (out, b)) in out.iter_mut().zip(b).enumerate() {
                    *out = place(x, width).map_or(*b, |x| a[x]);
                }
            } else {
                out.copy_from_slice(place(y, height).map_or(b, |y| from.row(y)));
            }
        }
        ZoomIn => {
            let zoom = smooth(0.5, 1.0, left);
            let place = |at: usize, size: usize| {
                let own = zoom * (at as f32 / size as f32 - 0.5) + 0.5;
                ((own * (size - 1) as f32).ceil() as usize).min(size - 1)
            };
            let first = from.row(place(y, height));
            let share = smooth(0.0, 0.5, left);
            for (x, (out, b)) in out.iter_mut().zip(b).enumerate() {
                *out = whole(mix(f32::from(first[place(x, width)]), f32::from(*b), share));
            }
        }
        Distance | FadeGrays => unreachable_here(out, a),
    }
}

/// These two are done by [`mixed`].
fn unreachable_here(out: &mut [u8], a: &[u8]) {
    out.copy_from_slice(a);
}

/// The first `at` samples of one row, and the others of the second.
fn beside(out: &mut [u8], first: &[u8], at: usize, second: &[u8]) {
    let at = at.min(out.len());
    out[..at].copy_from_slice(&first[..at]);
    out[at..].copy_from_slice(&second[at..]);
}

/// Take each pixel from the first row or from the second.
fn choose(out: &mut [u8], first: &[u8], second: &[u8], is_first: impl Fn(f32) -> bool) {
    for (x, ((out, a), b)) in out.iter_mut().zip(first).zip(second).enumerate() {
        *out = if is_first(x as f32) { *a } else { *b };
    }
}
