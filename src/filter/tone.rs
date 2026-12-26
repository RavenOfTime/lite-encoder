//! Filters that look at one sample at a time: brightness and contrast, gamma,
//! hue, negatives, and fading to a colour.

use super::format::{Family, Picture};
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// The filters here work on planes with one byte for a sample.
pub(super) fn check_planar(picture: &Picture) -> Result<()> {
    picture.check()?;
    let format = picture.format;
    let is_planar = (0..format.channel_count()).all(|channel| format.place(channel).step == 1);
    if format.family() == Family::Rgb || format.bits() > 8 || !is_planar {
        return Err(Error::Spec(format!("this filter does not work on {}", format.name())));
    }
    Ok(())
}

impl Picture {
    /// The rows of a plane without their padding, to be changed.
    pub(super) fn rows_mut(&mut self, plane: usize) -> impl Iterator<Item = &mut [u8]> {
        let (row, rows) = self.format.plane_size(plane, self.width, self.height);
        self.planes[plane].chunks_mut(self.strides[plane]).take(rows).map(move |all| &mut all[..row])
    }
}

/// A new value for every value of a sample, for each plane. A plane without a
/// table stays as it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tone {
    tables: [Option<Box<[u8; 256]>>; 3],
}

impl Tone {
    /// `of` gives the new value for a plane and an old value. Values that are not
    /// between 0 and 255 are cut off.
    pub fn new(of: impl Fn(usize, u8) -> f64) -> Tone {
        let table = |plane| {
            let mut table = Box::new([0; 256]);
            for (old, new) in (0..=255).zip(table.iter_mut()) {
                *new = of(plane, old).clamp(0.0, 255.0) as u8;
            }
            let is_change = (0..=255).zip(table.iter()).any(|(old, new)| old != *new);
            is_change.then_some(table)
        };
        Tone { tables: [table(0), table(1), table(2)] }
    }

    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        for plane in 0..picture.planes.len() {
            if let Some(table) = &self.tables[plane] {
                for row in picture.rows_mut(plane) {
                    row.iter_mut().for_each(|sample| *sample = table[usize::from(*sample)]);
                }
            }
        }
        Ok(())
    }
}

/// What ffmpeg's `eq` filter can change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Equaliser {
    /// 1 changes nothing. Below 0 light and dark change places.
    pub contrast: f64,
    /// From -1 to 1, where 1 is the whole way from black to white.
    pub brightness: f64,
    /// 0 is grey, 1 changes nothing.
    pub saturation: f64,
    /// Above 1 the middle gets lighter.
    pub gamma: f64,
    /// Gamma of red, green and blue.
    pub gammas: [f64; 3],
    /// How much of the gamma is applied, from 0 to 1.
    pub gamma_weight: f64,
}

impl Default for Equaliser {
    fn default() -> Self {
        Equaliser {
            contrast: 1.0,
            brightness: 0.0,
            saturation: 1.0,
            gamma: 1.0,
            gammas: [1.0; 3],
            gamma_weight: 1.0,
        }
    }
}

impl Equaliser {
    pub fn tone(&self) -> Tone {
        let [red, green, blue] = self.gammas;
        // Green makes up most of luma, and chroma is the distance of the others
        // from it.
        let gammas = [self.gamma * green, (blue / green).sqrt(), (red / green).sqrt()];
        let chroma = (self.saturation, 0.0);
        let lines = [(self.contrast, self.brightness), chroma, chroma];
        Tone::new(|plane, old| {
            let (old, (contrast, brightness)) = (f64::from(old), lines[plane]);
            let gamma = gammas[plane];
            if gamma == 1.0 {
                if contrast == 1.0 && brightness == 0.0 {
                    return old;
                }
                // Without gamma ffmpeg counts in whole numbers: brightness in
                // whole percents that are rounded down, and everything one step
                // darker. These are its results, not its way to them.
                let percent = (f64::from(brightness as f32) * 100.0 + 100.0).trunc();
                return (contrast * (old - 128.0)).floor() + (percent * 2.555).floor() - 128.0;
            }
            let level = contrast * (old / 255.0 - 0.5) + 0.5 + brightness;
            if level <= 0.0 {
                return 0.0;
            }
            let weight = self.gamma_weight;
            (level * (1.0 - weight) + level.powf(1.0 / gamma) * weight) * 256.0
        })
    }
}

/// Turns the colours around the circle of hues, and makes them stronger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hue {
    /// Of 65536.
    cos: i32,
    sin: i32,
    brightness: i32,
}

impl Hue {
    /// `angle` is in radians. A brightness of 10 makes black white.
    pub fn new(angle: f64, saturation: f64, brightness: f64) -> Hue {
        let fixed = |number: f64| (number * saturation * 65536.0).round() as i32;
        Hue {
            cos: fixed(angle.cos()),
            sin: fixed(angle.sin()),
            brightness: (brightness * 25.5) as i32,
        }
    }

    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        if self.brightness != 0 {
            let (add, less) = (self.brightness.clamp(0, 255) as u8, (-self.brightness).clamp(0, 255) as u8);
            for row in picture.rows_mut(0) {
                avx2::run(Lighter { row, add, less });
            }
        }
        if picture.planes.len() < 3 || (self.cos, self.sin) == (65536, 0) {
            return Ok(());
        }
        let mut second = std::mem::take(&mut picture.planes[2]);
        let stride = picture.strides[2];
        for (u, v) in picture.rows_mut(1).zip(second.chunks_mut(stride)) {
            let length = u.len();
            avx2::run(Turn { u, v: &mut v[..length], cos: self.cos, sin: self.sin });
        }
        picture.planes[2] = second;
        Ok(())
    }
}

struct Lighter<'a> {
    row: &'a mut [u8],
    add: u8,
    less: u8,
}

impl Kernel for Lighter<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for sample in self.row {
            *sample = sample.saturating_add(self.add).saturating_sub(self.less);
        }
    }
}

struct Turn<'a> {
    u: &'a mut [u8],
    v: &'a mut [u8],
    cos: i32,
    sin: i32,
}

impl Kernel for Turn<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Turn { u, v, cos, sin } = self;
        let back = |sum: i32| (((sum + (1 << 15)) >> 16) + 128).clamp(0, 255) as u8;
        for (u, v) in u.iter_mut().zip(v) {
            let (across, up) = (i32::from(*u) - 128, i32::from(*v) - 128);
            // At most 128 * 65536 * 10 * sqrt(2), which has room.
            *u = back(across * cos - up * sin);
            *v = back(across * sin + up * cos);
        }
    }
}

/// `255 - x` for the samples of some planes.
pub fn negate(picture: &mut Picture, planes: [bool; 3]) -> Result<()> {
    check_planar(picture)?;
    let count = picture.planes.len();
    for (plane, _) in planes.iter().enumerate().take(count).filter(|(_, is_meant)| **is_meant) {
        for row in picture.rows_mut(plane) {
            avx2::run(Negate(row));
        }
    }
    Ok(())
}

struct Negate<'a>(&'a mut [u8]);

impl Kernel for Negate<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        self.0.iter_mut().for_each(|sample| *sample = 255 - *sample);
    }
}

/// The colour of every sample, `part` of the picture and the rest of `colour`.
/// 1 leaves the picture as it is.
pub fn fade(picture: &mut Picture, colour: [u8; 3], part: f64) -> Result<()> {
    check_planar(picture)?;
    let part = (part.clamp(0.0, 1.0) * 65536.0).round() as u32;
    if part == 65536 {
        return Ok(());
    }
    let count = picture.planes.len();
    for (plane, colour) in colour.into_iter().enumerate().take(count) {
        let add = u32::from(colour) * (65536 - part) + (1 << 15);
        for row in picture.rows_mut(plane) {
            avx2::run(Fade { row, part, add });
        }
    }
    Ok(())
}

struct Fade<'a> {
    row: &'a mut [u8],
    part: u32,
    add: u32,
}

impl Kernel for Fade<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Fade { row, part, add } = self;
        for sample in row {
            *sample = ((u32::from(*sample) * part + add) >> 16) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::PixelFormat;
    use super::*;

    /// Every value in luma, and all in both chroma planes, with padding.
    fn ramp() -> Picture {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 256, 4).unwrap();
        for plane in 0..3 {
            let row = if plane == 0 { 256 } else { 128 };
            picture.strides[plane] = row + 3;
            let sample = |at: usize| match plane {
                0 => (at % 259) as u8,
                1 => (at % 131 * 2) as u8,
                _ => (at / 131 * 80 + 40) as u8,
            };
            picture.planes[plane] = (0..4 * (row + 3)).map(sample).collect();
        }
        picture
    }

    #[test]
    fn what_changes_nothing_leaves_every_sample() {
        let mut picture = ramp();
        Equaliser::default().tone().run(&mut picture).unwrap();
        Hue::new(0.0, 1.0, 0.0).run(&mut picture).unwrap();
        fade(&mut picture, [16, 128, 128], 1.0).unwrap();
        negate(&mut picture, [true; 3]).unwrap();
        negate(&mut picture, [true; 3]).unwrap();
        assert_eq!(picture, ramp());
    }

    /// The numbers are ffmpeg's, for each 32nd value from 0 on.
    #[test]
    fn contrast_and_gamma_are_near_those_of_ffmpeg() {
        let check = |equaliser: Equaliser, wanted: [u8; 8], slack: u8| {
            let mut picture = ramp();
            equaliser.tone().run(&mut picture).unwrap();
            let made: Vec<u8> = picture.row(0, 0).iter().step_by(32).copied().collect();
            let is_near = made.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= slack);
            assert!(is_near, "{equaliser:?}: {made:?}");
        };
        let usual = Equaliser::default();
        let contrast = Equaliser { contrast: 1.3, ..usual };
        check(contrast, [0, 2, 44, 85, 127, 168, 210, 252], 1);
        let brightness = Equaliser { brightness: 0.1, ..usual };
        check(brightness, [25, 57, 89, 121, 153, 185, 217, 249], 0);
        let darker = Equaliser { brightness: -0.2, ..usual };
        check(darker, [0, 0, 9, 41, 73, 105, 137, 169], 0);
        let slight = Equaliser { brightness: 0.06, ..usual };
        check(slight, [12, 44, 76, 108, 140, 172, 204, 236], 0);
        let gamma = Equaliser { gamma: 2.0, ..usual };
        check(gamma, [0, 90, 128, 157, 181, 202, 222, 239], 1);
    }

    #[test]
    fn a_quarter_turn_of_the_hue_swaps_the_chroma_planes() {
        let (mut picture, before) = (ramp(), ramp());
        Hue::new(std::f64::consts::FRAC_PI_2, 1.0, 1.0).run(&mut picture).unwrap();
        for y in 0..2 {
            for x in 1..128 {
                let (u, v) = (before.row(1, y)[x], before.row(2, y)[x]);
                assert_eq!((picture.row(1, y)[x], picture.row(2, y)[x]), (255 - v + 1, u));
            }
        }
        assert_eq!((picture.row(0, 0)[100], picture.row(0, 0)[250]), (125, 255));
    }

    #[test]
    fn a_fade_goes_all_the_way() {
        let mut picture = ramp();
        fade(&mut picture, [16, 128, 128], 0.5).unwrap();
        assert_eq!(picture.row(0, 0)[..5], [8, 9, 9, 10, 10]);
        assert_eq!(picture.row(1, 0)[0], 64);
        fade(&mut picture, [16, 100, 200], 0.0).unwrap();
        for (plane, value) in [16, 100, 200].into_iter().enumerate() {
            assert!(picture.row(plane, 1).iter().all(|&sample| sample == value));
        }
    }
}
