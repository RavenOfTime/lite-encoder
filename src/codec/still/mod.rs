//! Picture files that hold their pixels more or less as they are: netpbm's, TGA,
//! TIFF, QOI, Windows icons, PCX, the ones of SGI and Sun, and to read
//! Photoshop's and those of phones, HEIC and AVIF, which are coded like films. JPEG, PNG, GIF, BMP and WebP have modules of their own.
//!
//! All of them become pictures with 8-bit samples: grey in the full range, RGB,
//! or RGBA when the file says how much each pixel covers.

mod fax;
mod heif;
mod icon;
mod lzw;
mod pcx;
mod pnm;
mod psd;
mod qoi;
mod sgi;
mod sun;
mod tga;
mod tiff;

use std::path::Path;

use crate::filter::{Picture, PixelFormat, MAX_SIDE};
use crate::media::{PixelAspect, Rotation};
use crate::{Error, Result};

/// The formats of this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum StillKind {
    /// Netpbm's colours, grey, black and white, any of them, and floats.
    Ppm,
    Pgm,
    Pbm,
    Pam,
    Pfm,
    Tga,
    Tiff,
    Qoi,
    /// Of Windows: several sizes of one picture, of which the largest counts.
    Icon,
    Pcx,
    Sgi,
    Sun,
    /// Photoshop's, of which we only read the picture of all layers together.
    Psd,
    /// HEIC and AVIF, which we only read.
    Heif,
}

impl StillKind {
    pub const ALL: [StillKind; 14] = [
        StillKind::Ppm,
        StillKind::Pgm,
        StillKind::Pbm,
        StillKind::Pam,
        StillKind::Pfm,
        StillKind::Tga,
        StillKind::Tiff,
        StillKind::Qoi,
        StillKind::Icon,
        StillKind::Pcx,
        StillKind::Sgi,
        StillKind::Sun,
        StillKind::Psd,
        StillKind::Heif,
    ];

    /// ffmpeg's name for it.
    pub fn name(self) -> &'static str {
        match self {
            StillKind::Ppm => "ppm",
            StillKind::Pgm => "pgm",
            StillKind::Pbm => "pbm",
            StillKind::Pam => "pam",
            StillKind::Pfm => "pfm",
            StillKind::Tga => "targa",
            StillKind::Tiff => "tiff",
            StillKind::Qoi => "qoi",
            StillKind::Icon => "ico",
            StillKind::Pcx => "pcx",
            StillKind::Sgi => "sgi",
            StillKind::Sun => "sunrast",
            StillKind::Psd => "psd",
            StillKind::Heif => "heif",
        }
    }

    /// Whether we write it as well.
    pub fn is_written(self) -> bool {
        !matches!(self, StillKind::Psd | StillKind::Heif)
    }

    /// Whether the files we write say how much each pixel covers.
    pub fn keeps_alpha(self) -> bool {
        use StillKind::*;
        matches!(self, Pam | Tga | Tiff | Qoi | Icon | Sgi)
    }

    /// Whether there are no colours in such files.
    pub fn is_grey(self) -> bool {
        matches!(self, StillKind::Pgm | StillKind::Pbm)
    }

    /// By the ending of a file name, in small letters.
    pub fn from_ending(ending: &str) -> Option<StillKind> {
        Some(match ending {
            "ppm" | "pnm" => StillKind::Ppm,
            "pgm" => StillKind::Pgm,
            "pbm" => StillKind::Pbm,
            "pam" => StillKind::Pam,
            "pfm" => StillKind::Pfm,
            "tga" | "targa" | "vda" | "icb" | "vst" => StillKind::Tga,
            "tif" | "tiff" => StillKind::Tiff,
            "qoi" => StillKind::Qoi,
            "ico" | "cur" => StillKind::Icon,
            "pcx" => StillKind::Pcx,
            // Not "rgb", which is what files of bare pixels are called.
            "sgi" | "bw" => StillKind::Sgi,
            "sun" | "ras" | "im1" | "im8" | "im24" | "sunras" => StillKind::Sun,
            "psd" => StillKind::Psd,
            "heic" | "heif" | "hif" | "avif" | "avci" => StillKind::Heif,
            _ => return None,
        })
    }

    /// By the first bytes of a file. TGA has no mark there, so it is the last to be
    /// tried, and only a header that makes sense in every field counts.
    pub fn from_bytes(data: &[u8]) -> Option<StillKind> {
        if let Some(kind) = pnm::kind(data) {
            return Some(kind);
        }
        let checks = [
            (tiff::is_tiff(data), StillKind::Tiff),
            (data.starts_with(b"qoif"), StillKind::Qoi),
            (data.starts_with(b"8BPS\0\x01"), StillKind::Psd),
            (heif::is_heif(data), StillKind::Heif),
            (data.starts_with(&sun::MAGIC), StillKind::Sun),
            (sgi::is_sgi(data), StillKind::Sgi),
            (icon::is_icon(data), StillKind::Icon),
            (pcx::is_pcx(data), StillKind::Pcx),
            (tga::is_tga(data), StillKind::Tga),
        ];
        checks.iter().find(|(is_one, _)| *is_one).map(|&(_, kind)| kind)
    }

    pub fn from_path(path: &Path) -> Option<StillKind> {
        Self::from_ending(&path.extension()?.to_str()?.to_ascii_lowercase())
    }
}

/// A decoded file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Still {
    /// Grey in the full range, RGB or RGBA.
    pub picture: Picture,
    /// How far to turn it before showing it, which only TIFF says.
    pub rotation: Rotation,
    pub pixel_aspect: Option<PixelAspect>,
}

/// Decode a file of this kind.
pub fn decode(kind: StillKind, data: &[u8]) -> Result<Still> {
    let upright = |picture| Still { picture, rotation: Rotation::None, pixel_aspect: None };
    use StillKind::*;
    match kind {
        Ppm | Pgm | Pbm | Pam | Pfm => pnm::decode(data).map(upright),
        Tga => tga::decode(data).map(upright),
        Tiff => tiff::decode(data),
        Qoi => qoi::decode(data).map(upright),
        Icon => icon::decode(data).map(upright),
        Pcx => pcx::decode(data).map(upright),
        Sgi => sgi::decode(data).map(upright),
        Sun => sun::decode(data).map(upright),
        Psd => psd::decode(data).map(upright),
        Heif => heif::decode(data).map(upright),
    }
}

/// How long the netpbm file is that starts here, by its header. Nothing if that isn't
/// known, as for samples in the form of text.
pub(crate) fn netpbm_length(data: &[u8]) -> Option<usize> {
    pnm::length(data)
}

/// How a TIFF file is packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TiffPacking {
    None,
    PackBits,
    /// What every program reads that knows more than the two above.
    #[default]
    Lzw,
    Deflate,
}

/// Encode a picture in grey of the full range, RGB, RGBA or BGRA as a file. A
/// format without alpha drops it, and one without colours gets grey.
///
/// Only TIFF files say the shape of their pixels.
pub fn encode(
    kind: StillKind,
    picture: &Picture,
    packing: TiffPacking,
    pixel_aspect: Option<PixelAspect>,
) -> Result<Vec<u8>> {
    let pixels = Pixels::new(kind, picture)?;
    use StillKind::*;
    match kind {
        Ppm | Pgm | Pbm | Pam | Pfm => Ok(pnm::encode(kind, &pixels)),
        Tga => tga::encode(&pixels),
        Tiff => tiff::encode(&pixels, packing, pixel_aspect),
        Qoi => qoi::encode(&pixels),
        Icon => icon::encode(&pixels),
        Pcx => pcx::encode(&pixels),
        Sgi => sgi::encode(&pixels),
        Sun => Ok(sun::encode(&pixels)),
        Psd | Heif => Err(Error::Encode(format!("{} files are only read", kind.name().to_uppercase()))),
    }
}

/// A picture on its way into a file: rows without padding, with one, three or four
/// samples a pixel.
struct Pixels {
    width: usize,
    height: usize,
    channels: usize,
    samples: Vec<u8>,
}

impl Pixels {
    /// In the channels that this kind of file has.
    fn new(kind: StillKind, picture: &Picture) -> Result<Pixels> {
        let (width, height) = (picture.width as usize, picture.height as usize);
        // Where red, green, blue and alpha are.
        let (step, order): (usize, &[usize]) = match picture.format {
            PixelFormat::Gray => (1, &[0]),
            PixelFormat::Rgb24 => (3, &[0, 1, 2]),
            PixelFormat::Bgr24 => (3, &[2, 1, 0]),
            PixelFormat::Rgba => (4, &[0, 1, 2, 3]),
            PixelFormat::Bgra => (4, &[2, 1, 0, 3]),
            other => {
                let name = kind.name();
                return Err(Error::Encode(format!("{name} is made from RGB or grey, not {other:?}")));
            }
        };
        let is_grey = kind.is_grey();
        // These have no grey.
        let is_colour = matches!(kind, StillKind::Ppm | StillKind::Qoi | StillKind::Icon);
        let order = if order.len() == 4 && !kind.keeps_alpha() { &order[..3] } else { order };
        let order = if order.len() == 1 && is_colour { &[0, 0, 0] } else { order };
        let mut samples = Vec::with_capacity(width * height * order.len());
        for y in 0..height {
            let row = &picture.planes[0][y * picture.strides[0]..][..width * step];
            if is_grey && order.len() > 1 {
                samples.extend(row.chunks_exact(step).map(|pixel| grey(order, pixel)));
            } else if order.len() == step && order.is_sorted() {
                samples.extend_from_slice(row);
            } else {
                let pixels = row.chunks_exact(step);
                samples.extend(pixels.flat_map(|pixel| order.iter().map(|&i| pixel[i])));
            }
        }
        let channels = if is_grey { 1 } else { order.len() };
        Ok(Pixels { width, height, channels, samples })
    }

    fn rows(&self) -> std::slice::ChunksExact<'_, u8> {
        self.samples.chunks_exact(self.width * self.channels)
    }
}

/// How bright a pixel is, with the weights of ITU-R BT.601, as JPEG has them.
fn grey(order: &[usize], pixel: &[u8]) -> u8 {
    let [red, green, blue] = [0, 1, 2].map(|i| u32::from(pixel[order[i]]));
    ((red * 19_595 + green * 38_470 + blue * 7_471 + (1 << 15)) >> 16) as u8
}

/// The picture of rows without padding.
fn finished(width: usize, height: usize, channels: usize, samples: Vec<u8>) -> Picture {
    let format = match channels {
        1 => PixelFormat::Gray,
        3 => PixelFormat::Rgb24,
        _ => PixelFormat::Rgba,
    };
    debug_assert_eq!(samples.len(), width * height * channels);
    Picture {
        format,
        width: width as u32,
        height: height as u32,
        planes: vec![samples],
        strides: vec![width * channels],
    }
}

/// Refuse sizes that are no picture, or none that we can hold.
fn check_size(name: &str, width: u64, height: u64) -> Result<(usize, usize)> {
    let sides = 1..=u64::from(MAX_SIDE);
    if sides.contains(&width) && sides.contains(&height) {
        return Ok((width as usize, height as usize));
    }
    Err(Error::Decode(format!("{name}: a picture of {width}x{height}")))
}

/// Refuse a picture that is far larger than so few bytes can be: a few bytes of
/// header would otherwise take up a gigabyte. `most` is how many bytes one stored
/// byte can stand for.
fn check_length(name: &str, wanted: usize, stored: usize, most: usize) -> Result<()> {
    if wanted > 1 << 20 && wanted / most > stored {
        return Err(Error::Decode(format!("{name}: the file ends long before its pixels do")));
    }
    Ok(())
}

/// A sample of up to 16 bits in 8, rounded.
fn narrowed(value: u32, most: u32) -> u8 {
    ((value.min(most) * 255 + most / 2) / most) as u8
}

/// A sample that is a number from 0 for black to 1 for white, rounded.
fn from_float(value: f32) -> u8 {
    // What is no number becomes 0.
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Apple's PackBits, which TIFF and Photoshop use: a byte n up to 127 stands in
/// front of n + 1 bytes, one from 129 on says that the next is there 257 - n times.
/// Fills `out` as far as the data goes, and returns how much of the data it took.
fn unpack_bits(data: &[u8], out: &mut [u8]) -> usize {
    let (mut at, mut done) = (0, 0);
    while done < out.len() {
        let Some(&code) = data.get(at) else { break };
        at += 1;
        let code = usize::from(code);
        if code < 128 {
            let end = data.len().min(at + code + 1);
            let count = (end - at).min(out.len() - done);
            out[done..done + count].copy_from_slice(&data[at..at + count]);
            (at, done) = (end, done + count);
        } else if code > 128 {
            let Some(&value) = data.get(at) else { break };
            at += 1;
            let end = out.len().min(done + 257 - code);
            out[done..end].fill(value);
            done = end;
        }
    }
    at
}

/// The way there: runs of three and more as such, the rest as it is.
fn pack_bits(data: &[u8], out: &mut Vec<u8>) {
    let mut at = 0;
    while at < data.len() {
        let run = run_length(&data[at..], 128);
        if run >= 3 {
            out.extend([(257 - run) as u8, data[at]]);
            at += run;
            continue;
        }
        let start = at;
        while at < data.len() && at - start < 128 && run_length(&data[at..], 3) < 3 {
            at += 1;
        }
        out.push((at - start - 1) as u8);
        out.extend_from_slice(&data[start..at]);
    }
}

/// How often the first byte is there in a row, up to `most`.
fn run_length(data: &[u8], most: usize) -> usize {
    data.iter().take(most).take_while(|&&value| value == data[0]).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture with something of everything: runs, noise and slopes.
    pub(super) fn sample(channels: usize, width: usize, height: usize) -> Picture {
        let mut seed = 1_u32;
        let mut samples = Vec::new();
        for y in 0..height {
            for x in 0..width {
                for channel in 0..channels {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    samples.push(match (x / 9 + y / 4) % 3 {
                        0 => 40 * channel as u8 + 17,
                        1 => (seed >> 16) as u8,
                        _ => (3 * x + 5 * y + 60 * channel) as u8,
                    });
                }
            }
        }
        finished(width, height, channels, samples)
    }

    #[test]
    fn what_is_written_is_read_again() {
        use StillKind::*;
        for (width, height) in [(1, 1), (7, 5), (131, 40), (64, 64)] {
            for channels in [1, 3, 4] {
                let picture = sample(channels, width, height);
                for kind in StillKind::ALL.into_iter().filter(|kind| kind.is_written()) {
                    let file = encode(kind, &picture, TiffPacking::Lzw, None).unwrap();
                    assert_eq!(StillKind::from_bytes(&file), Some(kind), "{kind:?} {width}x{height}");
                    let back = decode(kind, &file).unwrap().picture;
                    let expected = match kind {
                        Pbm => continue,
                        Pgm if channels > 1 => continue,
                        _ if channels == 4 && !kind.keeps_alpha() => without_alpha(&picture),
                        Ppm | Qoi if channels == 1 => in_colour(&picture),
                        // Always with a mask, which here covers all.
                        Icon if channels < 4 => {
                            assert_eq!(back.format, PixelFormat::Rgba);
                            assert!(back.planes[0].iter().skip(3).step_by(4).all(|&a| a == 255));
                            let colours = if channels == 1 { in_colour(&picture) } else { picture.clone() };
                            assert!(without_alpha(&back) == colours, "{kind:?} {width}x{height}");
                            continue;
                        }
                        _ => picture.clone(),
                    };
                    assert!(back == expected, "{kind:?} {width}x{height}, {channels} channels");
                }
            }
        }
    }

    fn without_alpha(picture: &Picture) -> Picture {
        let samples = picture.planes[0].as_chunks::<4>().0.iter().flat_map(|pixel| &pixel[..3]);
        finished(picture.width as usize, picture.height as usize, 3, samples.copied().collect())
    }

    fn in_colour(picture: &Picture) -> Picture {
        let samples = picture.planes[0].iter().flat_map(|&grey| [grey; 3]);
        finished(picture.width as usize, picture.height as usize, 3, samples.collect())
    }

    #[test]
    fn tiff_files_can_be_packed_in_every_way() {
        for channels in [1, 3, 4] {
            let picture = sample(channels, 300, 90);
            for packing in
                [TiffPacking::None, TiffPacking::PackBits, TiffPacking::Lzw, TiffPacking::Deflate]
            {
                let file = encode(StillKind::Tiff, &picture, packing, None).unwrap();
                assert!(decode(StillKind::Tiff, &file).unwrap().picture == picture, "{packing:?}");
            }
        }
    }

    #[test]
    fn a_file_that_ends_early_or_is_damaged_does_no_harm() {
        let mut seed = 7_u32;
        for channels in [1, 3, 4] {
            let picture = sample(channels, 37, 21);
            for kind in StillKind::ALL.into_iter().filter(|kind| kind.is_written()) {
                let file = encode(kind, &picture, TiffPacking::Lzw, None).unwrap();
                for length in 0..file.len().min(600) {
                    let _ = decode(kind, &file[..length]);
                }
                for _ in 0..200 {
                    let mut file = file.clone();
                    for _ in 0..4 {
                        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                        // Most of it in the header, where it hurts.
                        let most = if seed & 1 << 30 == 0 { file.len() } else { file.len().min(200) };
                        let at = (seed >> 8) as usize % most;
                        file[at] ^= 1 << (seed >> 5 & 7);
                    }
                    let _ = decode(kind, &file);
                }
            }
        }
    }

    #[test]
    fn packed_bits_come_out_as_they_went_in() {
        let data: Vec<u8> = sample(1, 1000, 3).planes.remove(0);
        for length in [0, 1, 2, 3, 128, 129, 1000, 3000] {
            let mut packed = Vec::new();
            pack_bits(&data[..length], &mut packed);
            let mut out = vec![0; length];
            assert_eq!(unpack_bits(&packed, &mut out), packed.len());
            assert!(out == data[..length]);
        }
        // The example of TIFF 6.0, section 9 is Apple's.
        let packed = b"\xFE\xAA\x02\x80\x00\x2A\xFD\xAA\x03\x80\x00\x2A\x22\xF7\xAA";
        let mut out = [0; 24];
        assert_eq!(unpack_bits(packed, &mut out), packed.len());
        assert_eq!(out[..12], *b"\xAA\xAA\xAA\x80\x00\x2A\xAA\xAA\xAA\xAA\x80\x00");
    }
}
