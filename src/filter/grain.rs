//! Darker corners, and noise.

use super::blur::{limited, rounded};
use super::format::{Picture, PixelFormat};
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// Numbers that look like chance, the same for the same start (G. Marsaglia,
/// "Xorshift RNGs", Journal of Statistical Software, 2003).
#[derive(Debug, Clone, Copy)]
pub struct Chance(u64);

impl Chance {
    pub fn new(seed: u64) -> Self {
        // Every seed gives another row, 0 too, and none starts with 0.
        let mut mixed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Chance((mixed ^ (mixed >> 31)) | 1)
    }

    pub fn number(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// From 0 to below 1.
    pub fn part(&mut self) -> f64 {
        (self.number() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Whether a picture has planes of bytes, and which of them are chroma.
fn chroma(picture: &Picture) -> Result<[bool; 3]> {
    picture.check()?;
    match picture.format {
        PixelFormat::Yuv420p => Ok([false, true, true]),
        PixelFormat::Gbrp => Ok([false; 3]),
        other => Err(Error::Spec(format!("this takes yuv420p or gbrp, not {}", other.name()))),
    }
}

/// How a lens makes the corners darker: with the fourth power of the cosine of
/// the angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VignetteShape {
    /// In radians, for the corners.
    pub angle: f64,
    /// The brightest place.
    pub middle: (f64, f64),
    /// Whether to undo that.
    pub is_backward: bool,
    /// How wide it is for its height.
    pub aspect: f64,
}

/// A vignette for pictures of one size.
pub struct Vignette {
    size: (u32, u32),
    /// How much light is left for every pixel of luma.
    factors: Vec<f32>,
    /// Chance that is added, so that dark areas have no steps.
    dither: Vec<f32>,
    chance: Chance,
}

/// How many numbers of chance there are to take a row from.
const NUMBERS: usize = 4096;

impl Vignette {
    pub fn new(size: (u32, u32), shape: &VignetteShape, dithers: bool) -> Self {
        let mut chance = Chance::new(7);
        let number = |_| if dithers { chance.part() as f32 } else { 0.0 };
        let dither = (0..NUMBERS).map(number).collect();
        let mut vignette = Vignette { size, factors: Vec::new(), dither, chance };
        vignette.reshape(shape);
        vignette
    }

    /// Take another shape for the pictures to come.
    pub fn reshape(&mut self, shape: &VignetteShape) {
        let (width, height) = (f64::from(self.size.0), f64::from(self.size.1));
        let most = (width / 2.0).hypot(height / 2.0);
        let (wide, high) = match shape.aspect {
            aspect if aspect >= 1.0 => (1.0, aspect),
            aspect => (1.0 / aspect.max(1e-6), 1.0),
        };
        self.factors.clear();
        for y in 0..self.size.1 {
            let y = (f64::from(y) - shape.middle.1) * high;
            self.factors.extend((0..self.size.0).map(|x| {
                let far = ((f64::from(x) - shape.middle.0) * wide).hypot(y) / most;
                let left = if far > 1.0 { 0.0 } else { (shape.angle * far).cos().powi(4) };
                // Not without end, for what is nothing has to stay that.
                let back = 1.0 / left.max(1e-6);
                if shape.is_backward { back as f32 } else { left as f32 }
            }));
        }
    }

    pub fn run(&mut self, picture: &mut Picture) -> Result<()> {
        let is_chroma = chroma(picture)?;
        if (picture.width, picture.height) != self.size {
            return Err(Error::Spec("the picture has another size than the vignette".into()));
        }
        for (plane, is_chroma) in is_chroma.into_iter().enumerate() {
            let (width, _) = picture.format.plane_size(plane, picture.width, picture.height);
            let stride = picture.strides[plane];
            let mut narrow = vec![0.0; width];
            for (y, row) in picture.planes[plane].chunks_mut(stride).enumerate() {
                let row = &mut row[..width];
                let start = self.chance.number() as usize % (NUMBERS / 2);
                let dither = &self.dither[start..];
                let wide = self.size.0 as usize;
                if is_chroma {
                    let factors = &self.factors[2 * y * wide..][..wide];
                    let every = factors.iter().step_by(2);
                    narrow.iter_mut().zip(every).for_each(|(out, factor)| *out = *factor);
                    for (row, factors) in row.chunks_mut(NUMBERS / 2).zip(narrow.chunks(NUMBERS / 2)) {
                        avx2::run(Darken { row, factors, dither, zero: 127.0 });
                    }
                } else {
                    let factors = &self.factors[y * wide..][..wide];
                    for (row, factors) in row.chunks_mut(NUMBERS / 2).zip(factors.chunks(NUMBERS / 2)) {
                        avx2::run(Darken { row, factors, dither, zero: 0.0 });
                    }
                }
            }
        }
        Ok(())
    }
}

struct Darken<'a> {
    row: &'a mut [u8],
    factors: &'a [f32],
    dither: &'a [f32],
    zero: f32,
}

impl Kernel for Darken<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Darken { row, factors, dither, zero } = self;
        for ((own, factor), dither) in row.iter_mut().zip(factors).zip(dither) {
            let value = (f32::from(*own) - zero) * factor + zero + dither;
            // Only whole steps count.
            *own = rounded(limited(value - 0.499));
        }
    }
}

/// What the noise of one plane is like.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Grain {
    /// From 0 to 100.
    pub strength: u32,
    /// All steps come as often, and not mostly the small ones.
    pub is_uniform: bool,
    /// It is another one for every picture.
    pub is_temporal: bool,
    /// The mean of three, two of which were there in the picture before.
    pub is_averaged: bool,
    /// Half of it is a pattern.
    pub has_pattern: bool,
    pub seed: u64,
}

/// Puts noise on pictures.
pub struct NoiseMaker {
    /// For each plane, with the numbers to take rows from.
    planes: [(Grain, Vec<i16>); 3],
    count: u64,
}

impl NoiseMaker {
    pub fn new(grains: [Grain; 3]) -> Self {
        let numbers = |grain: Grain| {
            let mut chance = Chance::new(grain.seed);
            let strength = f64::from(grain.strength);
            // Seen from one end to the other, two of them have the same spread.
            let sigma = strength / 3.0_f64.sqrt();
            let pattern = [-1.0, 0.0, 1.0, 0.0];
            let number = |at: usize| {
                let mut own = if grain.is_uniform {
                    (chance.part() - 0.5) * strength
                } else {
                    // G. Box and M. Muller, 1958.
                    let far = (-2.0 * (1.0 - chance.part()).ln()).sqrt() * sigma;
                    far * (std::f64::consts::TAU * chance.part()).cos()
                };
                if grain.has_pattern {
                    own = own / 2.0 + pattern[at % 4] * strength / 4.0;
                }
                if grain.is_uniform { own.floor() } else { own.trunc() }.clamp(-128.0, 127.0) as i16
            };
            (0..NUMBERS).map(number).collect()
        };
        NoiseMaker { planes: grains.map(|grain| (grain, numbers(grain))), count: 0 }
    }

    /// The next picture.
    pub fn run(&mut self, picture: &mut Picture) -> Result<()> {
        /// The most samples that are done with numbers from one place.
        const PIECE: usize = NUMBERS / 2;

        chroma(picture)?;
        let count = self.count;
        self.count += 1;
        for (plane, (grain, numbers)) in self.planes.iter().enumerate() {
            if grain.strength == 0 {
                continue;
            }
            let time = if grain.is_temporal { count } else { 0 };
            let fields = if grain.is_averaged { 3 } else { 1 };
            // A row of chance for each picture that has a part in this one.
            let mut chances: [Chance; 3] = [0, 1, 2].map(|back: u64| {
                Chance::new(grain.seed ^ (time + 2 - back).wrapping_mul(0x1_0001) ^ (plane as u64) << 56)
            });
            let (width, _) = picture.format.plane_size(plane, picture.width, picture.height);
            let stride = picture.strides[plane];
            for (y, row) in picture.planes[plane].chunks_mut(stride).enumerate() {
                for row in row[..width].chunks_mut(PIECE) {
                    // A pattern has to stay where it is.
                    let step = if grain.has_pattern { 4 } else { 1 };
                    let shift = if grain.has_pattern { 2 * (y % 2) } else { 0 };
                    let parts = chances.each_mut().map(|chance| {
                        let start = chance.number() as usize % (NUMBERS - PIECE - 4);
                        &numbers[start / step * step + shift..][..row.len()]
                    });
                    match fields {
                        1 => avx2::run(Add { row, numbers: parts[0] }),
                        _ => avx2::run(AddMean { row, parts }),
                    }
                }
            }
        }
        Ok(())
    }
}

struct Add<'a> {
    row: &'a mut [u8],
    numbers: &'a [i16],
}

impl Kernel for Add<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (own, more) in self.row.iter_mut().zip(self.numbers) {
            *own = (i16::from(*own) + more).clamp(0, 255) as u8;
        }
    }
}

struct AddMean<'a> {
    row: &'a mut [u8],
    parts: [&'a [i16]; 3],
}

impl Kernel for AddMean<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let [a, b, c] = self.parts;
        for ((own, a), (b, c)) in self.row.iter_mut().zip(a).zip(b.iter().zip(c)) {
            // 85 of 256 are a third.
            let more = (i32::from(a + b + c) * 85) >> 8;
            *own = (i32::from(*own) + more).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(size: (u32, u32)) -> Picture {
        let mut picture = Picture::new(PixelFormat::Yuv420p, size.0, size.1).unwrap();
        picture.planes.iter_mut().for_each(|plane| plane.fill(128));
        picture
    }

    /// The mean and the spread of a plane that was 128.
    fn spread(plane: &[u8]) -> (f64, f64) {
        let count = plane.len() as f64;
        let mean = plane.iter().map(|&own| f64::from(own)).sum::<f64>() / count;
        let square = plane.iter().map(|&own| (f64::from(own) - mean).powi(2)).sum::<f64>();
        (mean - 128.0, (square / count).sqrt())
    }

    /// The numbers are those of ffmpeg's noise.
    #[test]
    fn noise_is_as_strong_as_in_ffmpeg() {
        let grain = Grain { strength: 20, ..Grain::default() };
        for (grain, wanted) in [
            (Grain { strength: 10, ..grain }, 5.37),
            (grain, 11.11),
            (Grain { strength: 60, ..grain }, 34.05),
            (Grain { is_uniform: true, ..grain }, 5.7),
            (Grain { is_averaged: true, ..grain }, 6.02),
            (Grain { has_pattern: true, ..grain }, 7.05),
        ] {
            let mut picture = grey((640, 200));
            NoiseMaker::new([grain, Grain::default(), grain]).run(&mut picture).unwrap();
            let (mean, own) = spread(&picture.planes[0]);
            assert!(mean.abs() < 1.5 && (own / wanted - 1.0).abs() < 0.12, "{grain:?} {mean} {own}");
            assert_eq!(spread(&picture.planes[1]), (0.0, 0.0));
            assert!(spread(&picture.planes[2]).1 > 4.0);
        }
    }

    #[test]
    fn only_temporal_noise_moves() {
        for is_temporal in [false, true] {
            let grain = Grain { strength: 20, is_temporal, ..Grain::default() };
            let mut maker = NoiseMaker::new([grain; 3]);
            let mut pictures = [grey((64, 64)), grey((64, 64))];
            pictures.iter_mut().for_each(|picture| maker.run(picture).unwrap());
            assert_eq!(pictures[0] == pictures[1], !is_temporal);
        }
    }

    /// The numbers are those of ffmpeg, without dither.
    #[test]
    fn corners_become_darker() {
        let angle = std::f64::consts::PI / 5.0;
        let shape =
            VignetteShape { angle, middle: (10.0, 20.0), is_backward: false, aspect: 1.0 };
        let mut picture = Picture::new(PixelFormat::Yuv420p, 64, 48).unwrap();
        for (plane, value) in picture.planes.iter_mut().zip([200, 90, 170]) {
            plane.fill(value);
        }
        Vignette::new((64, 48), &shape, false).run(&mut picture).unwrap();
        let luma = |x: usize, y: usize| picture.planes[0][y * 64 + x];
        assert_eq!([luma(0, 0), luma(40, 20), luma(50, 20), luma(51, 20)], [155, 126, 85, 0]);
        let chroma = [1, 2].map(|plane: usize| picture.planes[plane][10 * 32 + 20]);
        assert_eq!(chroma, [103, 154]);
    }
}
