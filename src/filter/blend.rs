//! Two pictures laid over each other: `blend` and `tblend`, and the mixes that
//! need a third picture or a transparency.

use super::format::Picture;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// What becomes of a sample `a` of the picture on top and a sample `b` of the
/// one below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendMode {
    Normal,
    Addition,
    /// Grey changes nothing, and what is above it adds.
    GrainMerge,
    And,
    Average,
    Burn,
    Darken,
    Difference,
    /// The difference, with grey for none.
    GrainExtract,
    Divide,
    Dodge,
    Exclusion,
    HardLight,
    Lighten,
    Multiply,
    Multiply128,
    Negation,
    Or,
    Overlay,
    Phoenix,
    PinLight,
    Reflect,
    Glow,
    Freeze,
    Heat,
    Screen,
    SoftLight,
    Subtract,
    VividLight,
    Xor,
    HardMix,
    LinearLight,
    Extremity,
    SoftDifference,
    Geometric,
    Harmonic,
    Bleach,
    Stain,
    Interpolate,
    HardOverlay,
}

use BlendMode::*;

impl BlendMode {
    /// All of them under the names that ffmpeg has for them.
    pub const NAMES: [(&'static str, BlendMode); 42] = [
        ("normal", Normal),
        ("addition", Addition),
        ("addition128", GrainMerge),
        ("grainmerge", GrainMerge),
        ("and", And),
        ("average", Average),
        ("burn", Burn),
        ("darken", Darken),
        ("difference", Difference),
        ("difference128", GrainExtract),
        ("grainextract", GrainExtract),
        ("divide", Divide),
        ("dodge", Dodge),
        ("exclusion", Exclusion),
        ("hardlight", HardLight),
        ("lighten", Lighten),
        ("multiply", Multiply),
        ("multiply128", Multiply128),
        ("negation", Negation),
        ("or", Or),
        ("overlay", Overlay),
        ("phoenix", Phoenix),
        ("pinlight", PinLight),
        ("reflect", Reflect),
        ("glow", Glow),
        ("freeze", Freeze),
        ("heat", Heat),
        ("screen", Screen),
        ("softlight", SoftLight),
        ("subtract", Subtract),
        ("vividlight", VividLight),
        ("xor", Xor),
        ("hardmix", HardMix),
        ("linearlight", LinearLight),
        ("extremity", Extremity),
        ("softdifference", SoftDifference),
        ("geometric", Geometric),
        ("harmonic", Harmonic),
        ("bleach", Bleach),
        ("stain", Stain),
        ("interpolate", Interpolate),
        ("hardoverlay", HardOverlay),
    ];
}

#[inline(always)]
fn multiplied(a: i32, b: i32) -> i32 {
    a * b / 255
}

#[inline(always)]
fn screened(times: i32, a: i32, b: i32) -> i32 {
    255 - times * ((255 - a) * (255 - b) / 255)
}

fn burnt(a: i32, b: i32) -> i32 {
    if a == 0 { 0 } else { (255 - ((255 - b) << 8) / a).max(0) }
}

fn dodged(a: i32, b: i32) -> i32 {
    if a == 255 { 255 } else { ((b << 8) / (255 - a)).min(255) }
}

/// What `by` leaves of the square of `of`.
fn reflected(of: i32, by: i32) -> i32 {
    if by == 255 { 255 } else { (of * of / (255 - by)).min(255) }
}

/// The modes that take a division, a root or a cosine, for one pair.
fn slowly(mode: BlendMode, a: i32, b: i32) -> i32 {
    match mode {
        Burn => burnt(a, b),
        Dodge => dodged(a, b),
        Divide => if b == 0 { 255 } else { 255 * a / b },
        Reflect => reflected(a, b),
        Glow => reflected(b, a),
        Freeze => 255 - reflected(255 - a, 255 - b),
        Heat => 255 - reflected(255 - b, 255 - a),
        VividLight if a < 128 => burnt(2 * a, b),
        VividLight => dodged(2 * (a - 128), b),
        SoftDifference if a > b => if b == 255 { 0 } else { (a - b) * 255 / (255 - b) },
        SoftDifference => if b == 0 { 0 } else { (b - a) * 255 / b },
        Geometric => f64::from(a * b).sqrt().round() as i32,
        Harmonic => if a + b == 0 { 0 } else { 2 * a * b / (a + b) },
        Interpolate => {
            let part = |own: i32| (f64::from(own) * std::f64::consts::PI / 255.0).cos();
            (255.0 * (2.0 - part(a) - part(b)) * 0.25).round_ties_even() as i32
        }
        HardOverlay if a == 255 => 255,
        HardOverlay if a > 127 => 255 * b / (510 - 2 * a),
        HardOverlay => 2 * a * b / 255,
        _ => a,
    }
}

fn rows<F: Fn(i32, i32) -> i32>(out: &mut [u8], [top, bottom]: [&[u8]; 2], opacity: f32, work: F) {
    avx2::run(Rows { out, top, bottom, opacity, work });
}

/// Both kinds of samples, one after the other, through `work`.
struct Rows<'a, F> {
    out: &'a mut [u8],
    top: &'a [u8],
    bottom: &'a [u8],
    /// How much of the result counts. The rest stays the top.
    opacity: f32,
    work: F,
}

impl<F: Fn(i32, i32) -> i32> Kernel for Rows<'_, F> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Rows { out, top, bottom, opacity, work } = self;
        let both = out.iter_mut().zip(top).zip(bottom);
        if opacity >= 1.0 {
            for ((out, a), b) in both {
                *out = work(i32::from(*a), i32::from(*b)).clamp(0, 255) as u8;
            }
            return;
        }
        for ((out, a), b) in both {
            let a = i32::from(*a);
            let made = work(a, i32::from(*b)).clamp(0, 255);
            *out = (a as f32 + (made - a) as f32 * opacity) as i32 as u8;
        }
    }
}

/// So much of the top, and the rest from below.
struct Fade<'a> {
    out: &'a mut [u8],
    top: &'a [u8],
    bottom: &'a [u8],
    opacity: f32,
}

impl Kernel for Fade<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let rest = 1.0 - self.opacity;
        for ((out, a), b) in self.out.iter_mut().zip(self.top).zip(self.bottom) {
            *out = (f32::from(*a) * self.opacity + f32::from(*b) * rest) as i32 as u8;
        }
    }
}

/// Lays the samples of one plane over each other.
pub struct Blender {
    mode: BlendMode,
    opacity: f32,
    /// For the slow modes what comes of every pair, by `a` and then `b`.
    table: Vec<u8>,
}

impl Blender {
    /// `opacity` goes from 0, where the top stays as it is, to 1. With
    /// [`BlendMode::Normal`] it is the bottom that is left with 0.
    pub fn new(mode: BlendMode, opacity: f64) -> Self {
        let is_slow = matches!(
            mode,
            Burn | Dodge | Divide | Reflect | Glow | Freeze | Heat | VividLight | SoftDifference
                | Geometric | Harmonic | Interpolate | HardOverlay
        );
        let pairs = if is_slow { 0..65536 } else { 0..0 };
        let table = pairs.map(|pair| slowly(mode, pair >> 8, pair & 255).clamp(0, 255) as u8);
        Blender { mode, opacity: opacity as f32, table: table.collect() }
    }

    /// One row of `out` from as many samples of the other two.
    pub fn row(&self, out: &mut [u8], top: &[u8], bottom: &[u8]) {
        let opacity = self.opacity;
        macro_rules! rows {
            ($work:expr) => { rows(out, [top, bottom], opacity, $work) };
        }
        if let Ok(table) = <&[u8; 65536]>::try_from(&self.table[..]) {
            return rows!(|a, b| i32::from(table[((a as usize) & 255) << 8 | (b as usize) & 255]));
        }
        match self.mode {
            Normal => avx2::run(Fade { out, top, bottom, opacity }),
            Addition => rows!(|a, b| a + b),
            GrainMerge => rows!(|a, b| a + b - 128),
            And => rows!(|a, b| a & b),
            Average => rows!(|a, b| (a + b) >> 1),
            Darken => rows!(|a, b| a.min(b)),
            Difference => rows!(|a, b| (a - b).abs()),
            GrainExtract => rows!(|a, b| 128 + a - b),
            Exclusion => rows!(|a, b| a + b - 2 * a * b / 255),
            HardLight => rows!(|a, b| {
                if b < 128 { 2 * multiplied(a, b) } else { screened(2, a, b) }
            }),
            Lighten => rows!(|a, b| a.max(b)),
            Multiply => rows!(multiplied),
            Multiply128 => rows!(|a, b| ((a - 128) as f32 * b as f32 / 32.0 + 128.0) as i32),
            Negation => rows!(|a, b| 255 - (255 - a - b).abs()),
            Or => rows!(|a, b| a | b),
            Overlay => rows!(|a, b| {
                if a < 128 { 2 * multiplied(a, b) } else { screened(2, a, b) }
            }),
            Phoenix => rows!(|a, b| a.min(b) - a.max(b) + 255),
            PinLight => rows!(|a, b| if b < 128 { a.min(2 * b) } else { a.max(2 * (b - 128)) }),
            Screen => rows!(|a, b| screened(1, a, b)),
            SoftLight => rows!(|a, b| {
                a * a / 255 + 2 * (b * (a * (255 - a) / 255) / 255)
            }),
            Subtract => rows!(|a, b| a - b),
            Xor => rows!(|a, b| a ^ b),
            HardMix => rows!(|a, b| if a < 255 - b { 0 } else { 255 }),
            LinearLight => rows!(|a, b| if b < 128 { b + 2 * a - 255 } else { b + 2 * (a - 128) }),
            Extremity => rows!(|a, b| (255 - a - b).abs()),
            // These two do not stop at the ends, but start again at the other.
            Bleach => rows!(|a, b| (255 - a - b) & 255),
            Stain => rows!(|a, b| (510 - a - b) & 255),
            _ => rows!(|a, _| a),
        }
    }
}

/// Lay `top` over `bottom`, with an own blender for every plane. The result is
/// written to `top`.
pub fn blend(top: &mut Picture, bottom: &Picture, blenders: &[&Blender]) -> Result<()> {
    alike(top, bottom)?;
    let mut row = vec![0; top.width as usize];
    for (plane, blender) in blenders.iter().enumerate().take(top.planes.len()) {
        if blender.mode == Normal && blender.opacity >= 1.0 {
            // This is what the top is already.
            continue;
        }
        let (width, height) = top.format.plane_size(plane, top.width, top.height);
        for y in 0..height {
            let start = y * top.strides[plane];
            let own = &mut top.planes[plane][start..][..width];
            blender.row(&mut row[..width], own, &bottom.row(plane, y)[..width]);
            own.copy_from_slice(&row[..width]);
        }
    }
    Ok(())
}

/// So much of the second picture, from 0 to 1, and the rest of the first.
pub fn mix(first: &Picture, second: &Picture, share: f64) -> Result<Picture> {
    alike(first, second)?;
    let mut made = first.clone();
    let share = (share.clamp(0.0, 1.0) * 65536.0).round() as i32;
    for (own, other) in made.planes.iter_mut().zip(&second.planes) {
        avx2::run(Mix { own, other, share });
    }
    Ok(made)
}

struct Mix<'a> {
    own: &'a mut [u8],
    other: &'a [u8],
    /// In 1/65536.
    share: i32,
}

impl Kernel for Mix<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (own, other) in self.own.iter_mut().zip(self.other) {
            let first = i32::from(*own);
            *own = (first + (((i32::from(*other) - first) * self.share + 32768) >> 16)) as u8;
        }
    }
}

/// An error if two pictures cannot be laid over each other.
pub(super) fn alike(one: &Picture, other: &Picture) -> Result<()> {
    one.check()?;
    other.check()?;
    let what = |own: &Picture| (own.format, own.width, own.height);
    if what(one) == what(other) {
        return Ok(());
    }
    let text = |own: &Picture| format!("{}x{} {}", own.width, own.height, own.format.name());
    Err(Error::Spec(format!("{} and {} do not go together", text(one), text(other))))
}

struct Masked<'a> {
    own: &'a mut [u8],
    other: &'a [u8],
    mask: &'a [u8],
}

impl Kernel for Masked<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for ((own, other), mask) in self.own.iter_mut().zip(self.other).zip(self.mask) {
            let mask = u32::from(*mask);
            *own = ((u32::from(*own) * (255 - mask) + u32::from(*other) * mask + 127) / 255) as u8;
        }
    }
}

/// Put `other` over `base` as far as `mask` says, plane by plane.
pub fn masked_merge(base: &mut Picture, other: &Picture, mask: &Picture) -> Result<()> {
    alike(base, other)?;
    alike(base, mask)?;
    for plane in 0..base.planes.len() {
        let (width, height) = base.format.plane_size(plane, base.width, base.height);
        for y in 0..height {
            let start = y * base.strides[plane];
            let own = &mut base.planes[plane][start..][..width];
            avx2::run(Masked { own, other: other.row(plane, y), mask: mask.row(plane, y) });
        }
    }
    Ok(())
}
