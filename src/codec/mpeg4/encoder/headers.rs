//! Writing what [`super::super::header`] reads.

use super::codes::Writer;
use crate::codec::mpeg4::header::{start, time_bits, PictureKind};
use crate::media::{Colour, PixelAspect};

/// What does not change from picture to picture.
#[derive(Debug, Clone)]
pub struct Stream {
    pub width: u32,
    pub height: u32,
    /// Parts of a second, and how many of them each picture lasts.
    pub ticks: u32,
    pub picture_ticks: u32,
    pub pixel_aspect: PixelAspect,
    pub colour: Colour,
    pub has_b_pictures: bool,
    pub has_quarter_samples: bool,
    /// What programs find that want to know who made a stream.
    pub maker: Option<&'static str>,
}

/// Visual objects of these profiles, table 6-39.
const SIMPLE: u32 = 1;
const ADVANCED_SIMPLE: u32 = 17;

impl Stream {
    fn is_simple(&self) -> bool {
        !self.has_b_pictures && !self.has_quarter_samples
    }

    /// Everything before the first picture.
    pub fn headers(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0, 0, 1, start::SEQUENCE, self.profile()]);
        // B pictures and quarter samples came with the later versions.
        let version = if self.is_simple() { 1 } else { 5 };
        let mut object = Writer::default();
        object.flag(true);
        object.put(version, 4);
        object.put(1, 3);
        object.put(1, 4);
        self.put_colour(&mut object);
        object.fill();
        out.extend_from_slice(&[0, 0, 1, start::OBJECT]);
        out.extend(object.finish());
        out.extend_from_slice(&[0, 0, 1, 0]);
        out.extend_from_slice(&[0, 0, 1, start::FIRST_LAYER]);
        out.extend(self.layer(version));
        if let Some(maker) = self.maker {
            out.extend_from_slice(&[0, 0, 1, start::USER_DATA]);
            out.extend_from_slice(maker.as_bytes());
        }
        out
    }

    /// The profile and its level by the size of a picture. There is none for
    /// more than the largest one, so such pictures get that.
    fn profile(&self) -> u8 {
        let macroblocks = self.width.div_ceil(16) * self.height.div_ceil(16);
        let levels: &[(u32, u8)] = if self.is_simple() {
            &[(99, 1), (396, 3), (1200, 4), (1620, 5), (u32::MAX, 6)]
        } else {
            &[(99, 0xf0), (396, 0xf3), (792, 0xf4), (u32::MAX, 0xf5)]
        };
        let level = levels.iter().find(|(most, _)| macroblocks <= *most);
        level.map_or(0xf5, |(_, code)| *code)
    }

    fn put_colour(&self, out: &mut Writer) {
        let Colour { primaries, transfer, matrix, full_range } = self.colour;
        let has_colour = [primaries, transfer, matrix].iter().any(|&code| code != Colour::UNSPECIFIED);
        out.flag(has_colour || full_range.is_some());
        if has_colour || full_range.is_some() {
            // The format it had before: unspecified.
            out.put(5, 3);
            out.flag(full_range == Some(true));
            out.flag(has_colour);
            if has_colour {
                for code in [primaries, transfer, matrix] {
                    out.put(code.into(), 8);
                }
            }
        }
    }

    fn layer(&self, version: u32) -> Vec<u8> {
        let mut out = Writer::default();
        out.flag(false);
        out.put(if self.is_simple() { SIMPLE } else { ADVANCED_SIMPLE }, 8);
        out.flag(true);
        out.put(version, 4);
        out.put(1, 3);
        let (across, down) = (self.pixel_aspect.width(), self.pixel_aspect.height());
        match (across, down) {
            (1, 1) => out.put(1, 4),
            (12, 11) => out.put(2, 4),
            (10, 11) => out.put(3, 4),
            (16, 11) => out.put(4, 4),
            (40, 33) => out.put(5, 4),
            _ => {
                let (across, down) = in_bytes(across, down);
                out.put(15, 4);
                out.put(across, 8);
                out.put(down, 8);
            }
        }
        out.flag(true);
        out.put(1, 2);
        out.flag(!self.has_b_pictures);
        out.flag(false);
        out.put(0, 2);
        out.flag(true);
        out.put(self.ticks, 16);
        out.flag(true);
        let is_fixed = self.picture_ticks < self.ticks;
        out.flag(is_fixed);
        if is_fixed {
            out.put(self.picture_ticks, time_bits(self.ticks));
        }
        for size in [self.width, self.height] {
            out.flag(true);
            out.put(size, 13);
        }
        out.flag(true);
        // Not interlaced, and no overlapped motion compensation.
        out.put(0b01, 2);
        // No sprites, 8 bits a sample, and the scaling of H.263.
        out.put(0, if version == 1 { 1 } else { 2 });
        out.put(0, 2);
        if version != 1 {
            out.flag(self.has_quarter_samples);
        }
        // No complexity estimation, no resync markers, no partitions.
        out.put(0b110, 3);
        if version != 1 {
            out.put(0, 2);
        }
        out.flag(false);
        out.fill();
        out.finish()
    }

    /// What is in front of the macroblocks of a picture.
    pub fn picture(&self, picture: &Opening) -> Writer {
        let mut out = Writer::default();
        out.put(0x100 | u32::from(start::PICTURE), 32);
        let kind = match picture.kind {
            PictureKind::Intra => 0,
            PictureKind::Predicted => 1,
            PictureKind::Bidirectional => 2,
            PictureKind::Sprite => 3,
        };
        out.put(kind, 2);
        for _ in 0..picture.seconds {
            out.flag(true);
        }
        out.put(0b01, 2);
        out.put(picture.ticks, time_bits(self.ticks));
        out.flag(true);
        out.flag(true);
        if picture.kind == PictureKind::Predicted {
            out.flag(picture.rounds_down);
        }
        // The DCs of intra blocks always have codes of their own.
        out.put(0, 3);
        out.put(picture.scale as u32, 5);
        let count = match picture.kind {
            PictureKind::Intra => 0,
            PictureKind::Bidirectional => 2,
            _ => 1,
        };
        for &f_code in &picture.f_code[..count] {
            out.put(f_code, 3);
        }
        out
    }
}

/// What the header of a picture says.
#[derive(Debug, Clone, Copy)]
pub struct Opening {
    pub kind: PictureKind,
    /// Whole seconds since the one that the last picture before this one began
    /// in, not counting B pictures, and the parts of the last second.
    pub seconds: u32,
    pub ticks: u32,
    pub rounds_down: bool,
    pub scale: i32,
    pub f_code: [u32; 2],
}

/// The nearest shape of a pixel whose terms fit a byte.
fn in_bytes(across: u32, down: u32) -> (u32, u32) {
    let most = across.max(down);
    if most <= 255 {
        return (across, down);
    }
    let shape = f64::from(across) / f64::from(down);
    let candidates = (1..=255u32).filter_map(|down| {
        let across = (shape * f64::from(down)).round() as u32;
        (1..=255).contains(&across).then_some((across, down))
    });
    let off = |(across, down): &(u32, u32)| (f64::from(*across) / f64::from(*down) / shape).ln().abs();
    let nearest = candidates.min_by(|a, b| off(a).total_cmp(&off(b)));
    nearest.unwrap_or(if across > down { (255, 1) } else { (1, 255) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mpeg4::header::{Layer, Maker, PictureHeader, Quirks};
    use crate::codec::mpeg4::stream::Info;

    fn stream() -> Stream {
        Stream {
            width: 854,
            height: 480,
            ticks: 30_000,
            picture_ticks: 1001,
            pixel_aspect: PixelAspect::SQUARE,
            colour: Colour::default(),
            has_b_pictures: false,
            has_quarter_samples: false,
            maker: None,
        }
    }

    #[test]
    fn headers_are_read_back() {
        for (has_b_pictures, has_quarter_samples) in [(false, false), (true, false), (true, true)] {
            for pixel_aspect in [(1, 1), (40, 33), (64, 45), (2000, 1001)] {
                let pixel_aspect = PixelAspect::new(pixel_aspect.0, pixel_aspect.1).unwrap();
                let colour = Colour { primaries: 1, transfer: 1, matrix: 1, full_range: Some(false) };
                let maker = has_b_pictures.then_some("XviD0062");
                let stream = Stream {
                    has_b_pictures, has_quarter_samples, pixel_aspect, colour, maker, ..stream()
                };
                let headers = stream.headers();
                let info = Info::read(&headers).unwrap();
                assert_eq!((info.width, info.height, info.colour), (854, 480, colour));
                let read = info.pixel_aspect.unwrap();
                let shape = |shape: PixelAspect| f64::from(shape.width()) / f64::from(shape.height());
                assert!((shape(read) / shape(pixel_aspect) - 1.0).abs() < 1.1e-3);
                let expected = if has_b_pictures { Maker::XviD { build: 62 } } else { Maker::Unknown };
                assert_eq!(info.maker, expected);
                let version = if stream.is_simple() { 1 } else { 5 };
                let layer = Layer::read(&stream.layer(version), 1).unwrap();
                assert_eq!(layer.unsupported, None);
                assert_eq!((layer.ticks, layer.picture_ticks), (30_000, Some(1001)));
                assert_eq!(layer.low_delay, Some(!has_b_pictures));
                assert_eq!(layer.has_quarter_samples, has_quarter_samples);
                assert!(!layer.has_resync_markers && layer.matrices.is_none());

                for kind in [PictureKind::Intra, PictureKind::Predicted, PictureKind::Bidirectional] {
                    let is_p = kind == PictureKind::Predicted;
                    let opening = Opening {
                        kind, seconds: 2, ticks: 29_999, rounds_down: is_p, scale: 31, f_code: [3, 7],
                    };
                    let mut out = stream.picture(&opening);
                    let count = out.len();
                    out.fill();
                    let bytes = out.finish();
                    let read = PictureHeader::read(&bytes[4..], &layer, Quirks::default()).unwrap();
                    assert_eq!((read.kind, read.seconds, read.ticks), (kind, 2, 29_999));
                    assert_eq!((read.rounds_down, read.scale), (is_p, 31));
                    assert_eq!(read.data_at, count - 32);
                    if kind == PictureKind::Bidirectional {
                        assert_eq!(read.f_code, [3, 7]);
                    }
                }
            }
        }
    }
}
