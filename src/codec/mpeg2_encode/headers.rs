//! What comes before the slices: ITU-T H.262, 6.2.2 and 6.2.3.

use super::codes::Writer;
use super::row::Tools;
use super::Limit;
use crate::codec::h264::scan::Scan;
use crate::codec::mpeg2::header::{extension, start, PictureKind};
use crate::media::{Colour, PixelAspect};

/// What stays the same for a whole stream.
#[derive(Debug, Clone)]
pub struct Stream {
    pub is_mpeg1: bool,
    pub width: u32,
    pub height: u32,
    pub rate: FrameRate,
    pub pixel_aspect: PixelAspect,
    pub colour: Colour,
    /// Whether chroma has all lines that luma has.
    pub is_422: bool,
    /// Which field of a frame is shown first, if they are not of the same moment.
    pub scan: Scan,
    pub limit: Option<Limit>,
}

/// How many pictures there are in a second, as a sequence header says it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRate {
    /// The row of Table 6-4.
    code: u32,
    /// One less than what that is multiplied by, and than what divides it.
    more: u32,
    less: u32,
}

/// Table 6-4.
const RATES: [(u32, u32); 8] =
    [(24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1), (60000, 1001), (60, 1)];

impl FrameRate {
    /// The one that is exactly so many pictures in so many seconds, if there is
    /// one.
    pub fn exactly((pictures, seconds): (u32, u32), is_mpeg1: bool) -> Option<Self> {
        if pictures == 0 || seconds == 0 {
            return None;
        }
        Self::all(is_mpeg1).find(|rate| {
            let (a, b) = rate.fraction();
            u64::from(a) * u64::from(seconds) == u64::from(pictures) * u64::from(b)
        })
    }

    /// The one that is nearest.
    pub fn nearest((pictures, seconds): (u32, u32), is_mpeg1: bool) -> (u32, u32) {
        let wanted = f64::from(pictures.max(1)) / f64::from(seconds.max(1));
        let off = |rate: &Self| {
            let (a, b) = rate.fraction();
            (f64::from(a) / f64::from(b) / wanted).ln().abs()
        };
        let nearest = Self::all(is_mpeg1).min_by(|a, b| off(a).total_cmp(&off(b)));
        nearest.expect("there are some").fraction()
    }

    /// Those of the table first. MPEG-2 can multiply and divide them.
    fn all(is_mpeg1: bool) -> impl Iterator<Item = Self> {
        let count = if is_mpeg1 { 1 } else { 4 * 32 };
        (0..count).flat_map(|i| (1..=8).map(move |code| Self { code, more: i % 4, less: i / 4 }))
    }

    /// So many pictures in so many seconds.
    fn fraction(&self) -> (u32, u32) {
        let (pictures, seconds) = RATES[self.code as usize - 1];
        (pictures * (self.more + 1), seconds * (self.less + 1))
    }
}

/// What a decoder of a level can do at least, Tables 8-10 to 8-13, for the Main
/// Profile: the code of the level, how large and how many pictures, how many
/// samples of luma a second, bits a second, and bits in its buffer.
struct Level {
    code: u32,
    size: (u32, u32),
    pictures: u32,
    samples: u64,
    rate: u64,
    buffer: u64,
}

/// Bits that sizes of buffers are counted in.
const BUFFER_UNIT: u64 = 16 * 1024;

const LEVELS: [Level; 4] = [
    Level { code: 10, size: (352, 288), pictures: 30, samples: 3_041_280, rate: 4_000_000, buffer: 475_136 },
    Level { code: 8, size: (720, 576), pictures: 30, samples: 10_368_000, rate: 15_000_000, buffer: 1_835_008 },
    Level { code: 6, size: (1440, 1152), pictures: 60, samples: 47_001_600, rate: 60_000_000, buffer: 7_340_032 },
    Level { code: 4, size: (1920, 1152), pictures: 60, samples: 62_668_800, rate: 80_000_000, buffer: 9_781_248 },
];

impl Stream {
    /// A limit as the header can say it: rates in units of 400 bits and buffers of
    /// 16 kbit. What is a little less than was asked for keeps the limit as well.
    pub fn limit(limit: Limit) -> Limit {
        let buffer = (limit.buffer / BUFFER_UNIT).max(1) * BUFFER_UNIT;
        Limit { max_rate: (limit.max_rate / 400).max(1) * 400, buffer }
    }

    /// What a picture's header says about its first bits being in the buffer for so
    /// many seconds. The bytes before the end of its start code were there earlier.
    pub fn delay(&self, seconds: f64, before: usize) -> u16 {
        let rate = self.limit.map_or(f64::MAX, |limit| limit.max_rate as f64);
        (90_000.0 * (seconds - 8.0 * before as f64 / rate)).clamp(0.0, 65_534.0) as u16
    }

    /// The lowest level that is enough, or the highest one.
    fn level(&self) -> &'static Level {
        let (pictures, seconds) = self.rate.fraction();
        let samples = u64::from(self.width) * u64::from(self.height) * u64::from(pictures);
        let is_enough = |level: &&Level| {
            self.width <= level.size.0
                && self.height <= level.size.1
                && pictures <= level.pictures * seconds
                && samples <= level.samples * u64::from(seconds)
                && self.limit.is_none_or(|limit| limit.max_rate <= level.rate && limit.buffer <= level.buffer)
        };
        // Hardly any decoder is only for the lowest level.
        LEVELS[1..].iter().find(is_enough).unwrap_or(&LEVELS[3])
    }

    /// The code for the shape of the pictures: of the whole one, Table 6-3, or in
    /// MPEG-1 of one pixel, ISO/IEC 11172-2, 2.4.3.2.
    fn aspect_code(&self) -> u32 {
        let pixel = f64::from(self.pixel_aspect.width()) / f64::from(self.pixel_aspect.height());
        let shapes: &[f64] = if self.is_mpeg1 {
            &[
                1.0, 0.6735, 0.7031, 0.7615, 0.8055, 0.8437, 0.8935, 0.9157, 0.9815, 1.0255, 1.0695,
                1.0950, 1.1575, 1.2015,
            ]
        } else {
            &[1.0, 4.0 / 3.0, 16.0 / 9.0, 2.21]
        };
        let off = |i: usize| {
            let shape = match (self.is_mpeg1, i) {
                (_, 0) => 1.0,
                (true, _) => 1.0 / shapes[i],
                (false, _) => shapes[i] * f64::from(self.height) / f64::from(self.width),
            };
            (shape / pixel).ln().abs()
        };
        let nearest = (0..shapes.len()).min_by(|&a, &b| off(a).total_cmp(&off(b)));
        nearest.unwrap_or(0) as u32 + 1
    }

    /// The sequence header with its extensions.
    pub fn header(&self) -> Vec<u8> {
        let mut out = Writer::default();
        let level = self.level();
        // Without a limit nobody knows. All ones mean that in MPEG-1.
        let unknown = if self.is_mpeg1 { 400 * 0x3ffff } else { level.rate };
        let (rate, buffer) = self.limit.map_or((unknown, level.buffer), |limit| (limit.max_rate, limit.buffer));
        let rate = rate.div_ceil(400).min((1 << 30) - 1) as u32;
        let buffer = buffer.div_ceil(BUFFER_UNIT).clamp(1, (1 << 18) - 1) as u32;
        out.start(start::SEQUENCE);
        out.put(self.width & 0xfff, 12);
        out.put(self.height & 0xfff, 12);
        out.put(self.aspect_code(), 4);
        out.put(self.rate.code, 4);
        out.put(if self.is_mpeg1 { rate.min(0x3ffff) } else { rate & 0x3ffff }, 18);
        out.flag(true);
        out.put(if self.is_mpeg1 { buffer.min(0x3ff) } else { buffer & 0x3ff }, 10);
        out.flag(self.is_mpeg1 && self.is_constrained());
        // Both matrices are the usual ones.
        out.put(0, 2);
        if self.is_mpeg1 {
            return out.finish();
        }
        out.start(start::EXTENSION);
        out.put(extension::SEQUENCE, 4);
        // 4:2:2 has a profile of its own, whose levels have other numbers.
        let profile = match (self.is_422, level.code) {
            (false, level) => 4 << 4 | level,
            (true, 8) => 0x85,
            (true, 6) => 0x83,
            (true, _) => 0x82,
        };
        out.put(profile, 8);
        out.flag(self.scan == Scan::Progressive);
        out.put(1 + u32::from(self.is_422), 2);
        out.put(self.width >> 12, 2);
        out.put(self.height >> 12, 2);
        out.put(rate >> 18, 12);
        out.flag(true);
        out.put(buffer >> 10, 8);
        // Pictures may have to wait for others that are shown later.
        out.flag(false);
        out.put(self.rate.more, 2);
        out.put(self.rate.less, 5);
        if self.colour.is_known() {
            out.start(start::EXTENSION);
            out.put(extension::SEQUENCE_DISPLAY, 4);
            // The kind of television is not known.
            out.put(5, 3);
            out.flag(true);
            for code in [self.colour.primaries, self.colour.transfer, self.colour.matrix] {
                out.put(code.into(), 8);
            }
            out.put(self.width, 14);
            out.flag(true);
            out.put(self.height, 14);
        }
        out.finish()
    }

    /// Whether every decoder of MPEG-1 has to be able to show the stream,
    /// ISO/IEC 11172-2, 2.4.3.2.
    fn is_constrained(&self) -> bool {
        let macroblocks = u64::from(self.width.div_ceil(16) * self.height.div_ceil(16));
        let (pictures, seconds) = self.rate.fraction();
        self.width <= 768
            && self.height <= 576
            && macroblocks <= 396
            && macroblocks * u64::from(pictures) <= 396 * 25 * u64::from(seconds)
            && pictures <= 30 * seconds
            && self.limit.is_some_and(|limit| limit.max_rate <= 1_856_000 && limit.buffer <= 20 * 16 * 1024)
    }

    /// The header of a group of pictures. `number` is that of the first one that
    /// is shown. A group is closed if none of its pictures needs one before it.
    pub fn group(&self, number: u64, is_closed: bool) -> Vec<u8> {
        let mut out = Writer::default();
        let (pictures, seconds) = self.rate.fraction();
        // The clock counts whole pictures, and is slow if there are not quite as
        // many.
        let each = u64::from(pictures.div_ceil(seconds)).min(60);
        let time = number / each;
        out.start(start::GROUP);
        out.flag(false);
        out.put((time / 3600 % 24) as u32, 5);
        out.put((time / 60 % 60) as u32, 6);
        out.flag(true);
        out.put((time % 60) as u32, 6);
        out.put((number % each) as u32, 6);
        out.flag(is_closed);
        out.flag(false);
        out.finish()
    }

    /// Adds the header of a picture.
    pub fn picture(&self, opening: &Opening, tools: &Tools, out: Vec<u8>) -> Vec<u8> {
        let mut out = Writer::after(out);
        let kind = match opening.kind {
            PictureKind::Intra | PictureKind::DcOnly => 1,
            PictureKind::Predicted => 2,
            PictureKind::Bidirectional => 3,
        };
        out.start(start::PICTURE);
        out.put(opening.number & 1023, 10);
        out.put(kind, 3);
        out.put(opening.delay.into(), 16);
        for direction in 0..kind as usize - 1 {
            // Vectors count half samples. In MPEG-2 this is not used, 6.3.9.
            out.flag(false);
            out.put(if self.is_mpeg1 { opening.f_code[direction][0] } else { 7 }, 3);
        }
        out.flag(false);
        if self.is_mpeg1 {
            return out.finish();
        }
        out.start(start::EXTENSION);
        out.put(extension::PICTURE_CODING, 4);
        for direction in 0..2 {
            for part in 0..2 {
                let is_used = direction + 1 < kind as usize;
                out.put(if is_used { opening.f_code[direction][part] } else { 15 }, 4);
            }
        }
        out.put(tools.dc_precision, 2);
        // A frame, not a field.
        out.put(3, 2);
        let is_progressive = self.scan == Scan::Progressive;
        out.flag(self.scan == Scan::TopFieldFirst);
        // Whether no macroblock uses fields.
        out.flag(is_progressive);
        out.flag(false);
        out.flag(opening.has_fine_scales);
        out.flag(tools.has_intra_codes);
        out.flag(tools.has_alternate_scan);
        out.flag(false);
        // Chroma belongs to whole frames, if it has half the lines.
        out.flag(is_progressive && !self.is_422);
        out.flag(is_progressive);
        out.flag(false);
        out.finish()
    }
}

/// What the header of a picture says about it.
#[derive(Debug, Clone, Copy)]
pub struct Opening {
    pub kind: PictureKind,
    /// Its place in the group, in the order they are shown.
    pub number: u32,
    /// How long the first bits of it are in the buffer at a constant rate, or all
    /// ones.
    pub delay: u16,
    /// The scale of all macroblocks that have none of their own, as it is sent.
    pub code: u32,
    /// Whether the codes stand for the scales of Table 7-6 in the column for
    /// `q_scale_type` 1.
    pub has_fine_scales: bool,
    /// The range of the vectors: forward and backward, each across and down.
    pub f_code: [[u32; 2]; 2],
}
