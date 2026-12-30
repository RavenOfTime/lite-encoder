//! Everything before the macroblocks: ISO/IEC 14496-2, 6.2.2 to 6.2.6 and 6.3.2
//! to 6.3.6.

use std::sync::Arc;

use super::tables;
use crate::codec::mpeg2::bits::Bits;
use crate::media::{Colour, PixelAspect};

/// The last byte of a start code.
pub mod start {
    pub const FIRST_LAYER: u8 = 0x20;
    pub const LAST_LAYER: u8 = 0x2f;
    pub const SEQUENCE: u8 = 0xb0;
    pub const SEQUENCE_END: u8 = 0xb1;
    pub const USER_DATA: u8 = 0xb2;
    pub const GROUP: u8 = 0xb3;
    pub const OBJECT: u8 = 0xb5;
    pub const PICTURE: u8 = 0xb6;
}

/// The matrices that the levels of a block are multiplied by, each by row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matrices {
    pub intra: [u8; 64],
    pub other: [u8; 64],
}

/// Whether pictures are predicted from a warped one, `sprite_enable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sprite {
    #[default]
    None,
    /// One large still picture from which all others are cut out.
    Static,
    /// The picture before, moved as a whole: global motion compensation.
    Global,
}

/// What a video object layer header says, or a short header in its place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
    pub width: u32,
    pub height: u32,
    /// The parts of a second that times are counted in.
    pub ticks: u32,
    /// How many of them each picture lasts, if that is always the same.
    pub picture_ticks: Option<u32>,
    pub pixel_aspect: Option<PixelAspect>,
    /// Whether there are no B pictures, if the header says anything about it.
    pub low_delay: Option<bool>,
    pub is_interlaced: bool,
    pub sprite: Sprite,
    /// How many points say how a picture is warped, 3 at most for
    /// [`Sprite::Global`].
    pub warp_points: usize,
    /// Warped places have 2 to the power of 1 + this parts of a sample.
    pub warp_accuracy: u32,
    /// Set for the first way of quantisation, that of MPEG-2. Without it, it is
    /// the one of H.263.
    pub matrices: Option<Arc<Matrices>>,
    pub has_quarter_samples: bool,
    pub has_resync_markers: bool,
    pub is_partitioned: bool,
    pub has_reversible_codes: bool,
    /// How many bits of complexity estimation are in the header of an I, P, B
    /// and S picture.
    complexity_bits: [u32; 4],
    /// Video with a short header, which is baseline H.263.
    pub is_short: bool,
    /// Something this decoder has not got.
    pub unsupported: Option<&'static str>,
}

impl Layer {
    /// Reads a header from behind its start code. `None` if it is damaged.
    /// `version` is the one of the visual object it belongs to.
    pub fn read(data: &[u8], version: u32) -> Option<Self> {
        let bits = &mut Bits::new(data);
        let mut unsupported = None;
        bits.read(1); // random_accessible_vol
        bits.read(8); // video_object_type_indication
        let mut version = version;
        if bits.flag() {
            version = bits.read(4);
            bits.read(3);
        }
        let pixel_aspect = match bits.read(4) {
            1 => PixelAspect::new(1, 1),
            2 => PixelAspect::new(12, 11),
            3 => PixelAspect::new(10, 11),
            4 => PixelAspect::new(16, 11),
            5 => PixelAspect::new(40, 33),
            15 => PixelAspect::new(u64::from(bits.read(8)), u64::from(bits.read(8))),
            _ => None,
        };
        let mut low_delay = None;
        if bits.flag() {
            if bits.read(2) != 1 {
                unsupported = Some("chroma other than 4:2:0");
            }
            low_delay = Some(bits.flag());
            if bits.flag() {
                // The buffer of the decoder, 79 bits with their markers.
                for count in [16, 16, 16, 15, 16] {
                    bits.read(count);
                }
            }
        }
        let shape = bits.read(2);
        if shape != 0 {
            // Its size stands in each picture, and what follows is different.
            return Some(Self {
                unsupported: Some("video objects that are no rectangles"),
                ..Self::blank()
            });
        }
        bits.read(1);
        let ticks = bits.read(16);
        bits.read(1);
        if ticks == 0 {
            return None;
        }
        let picture_ticks = bits.flag().then(|| bits.read(time_bits(ticks)));
        bits.read(1);
        let width = bits.read(13);
        bits.read(1);
        let height = bits.read(13);
        bits.read(1);
        if width == 0 || height == 0 {
            return None;
        }
        let is_interlaced = bits.flag();
        // Whether it has no overlapped motion compensation. None of the profiles
        // here has that, and an encoder that says so does not use it.
        bits.read(1);
        let sprite = match bits.read(if version == 1 { 1 } else { 2 }) {
            0 => Sprite::None,
            1 => Sprite::Static,
            2 => Sprite::Global,
            _ => return None,
        };
        let (mut warp_points, mut warp_accuracy) = (0, 0);
        if sprite != Sprite::None {
            if sprite == Sprite::Static {
                unsupported = Some("static sprites");
                for _ in 0..4 {
                    bits.read(14);
                }
            }
            warp_points = bits.read(6) as usize;
            warp_accuracy = bits.read(2);
            if bits.flag() {
                unsupported = Some("sprites that change their brightness");
            }
            if sprite == Sprite::Static {
                bits.read(1);
            } else if warp_points > 3 {
                return None;
            }
        }
        if bits.flag() {
            unsupported = Some("samples with other than 8 bits");
            bits.read(8);
        }
        let matrices = bits.flag().then(|| {
            let mut read = |default: [u8; 64]| {
                if bits.flag() { read_matrix(bits) } else { default }
            };
            Arc::new(Matrices {
                intra: read(tables::INTRA_MATRIX),
                other: read(tables::OTHER_MATRIX),
            })
        });
        let has_quarter_samples = version != 1 && bits.flag();
        let complexity_bits = if bits.flag() { [0; 4] } else { read_complexity(bits) };
        let has_resync_markers = !bits.flag();
        let is_partitioned = bits.flag();
        let has_reversible_codes = is_partitioned && bits.flag();
        // Some encoders that say version 2 leave out its last two flags. Then
        // what follows is right only without them.
        let short_end = &mut bits.clone();
        let has_short_end = !short_end.flag() && is_at_end(short_end, data);
        if version != 1 && !has_short_end {
            if bits.flag() {
                unsupported = Some("prediction from chosen pictures (NEWPRED)");
                bits.read(3);
            }
            if bits.flag() {
                unsupported = Some("pictures of reduced resolution");
            }
        }
        if bits.flag() {
            unsupported = Some("scalable video");
        }
        if bits.is_overrun() {
            return None;
        }
        Some(Self {
            width,
            height,
            ticks,
            picture_ticks,
            pixel_aspect,
            low_delay,
            is_interlaced,
            sprite,
            warp_points,
            warp_accuracy,
            matrices,
            has_quarter_samples,
            has_resync_markers,
            is_partitioned,
            has_reversible_codes,
            complexity_bits,
            is_short: false,
            unsupported,
        })
    }

    fn blank() -> Self {
        Self {
            width: 16,
            height: 16,
            ticks: 1,
            picture_ticks: None,
            pixel_aspect: None,
            low_delay: None,
            is_interlaced: false,
            sprite: Sprite::None,
            warp_points: 0,
            warp_accuracy: 0,
            matrices: None,
            has_quarter_samples: false,
            has_resync_markers: false,
            is_partitioned: false,
            has_reversible_codes: false,
            complexity_bits: [0; 4],
            is_short: false,
            unsupported: None,
        }
    }

    /// What holds for video with a short header, 6.3.6.2. `size` is one of the
    /// five there are.
    fn short((width, height): (u32, u32)) -> Self {
        Self {
            width,
            height,
            ticks: 30_000,
            picture_ticks: Some(1001),
            pixel_aspect: PixelAspect::new(12, 11),
            low_delay: Some(true),
            is_short: true,
            ..Self::blank()
        }
    }

    /// How many bits a part of a second has.
    pub fn time_bits(&self) -> u32 {
        time_bits(self.ticks)
    }

    /// Whether pictures of the other one can be predicted from those of this.
    pub fn has_size_of(&self, other: &Self) -> bool {
        (self.width, self.height) == (other.width, other.height)
    }
}

/// Whether nothing is left but what fills up the last byte: a zero and ones.
fn is_at_end(bits: &mut Bits, data: &[u8]) -> bool {
    let end = 8 * data.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1);
    let left = end.wrapping_sub(bits.position());
    matches!(left, 1..=8) && bits.read(left as u32) == (1 << (left - 1)) - 1
}

/// How many bits a number of ticks has.
pub fn time_bits(ticks: u32) -> u32 {
    (32 - (ticks - 1).leading_zeros()).max(1)
}

/// A matrix in zigzag order, which can end early: then the last value counts
/// for the rest.
fn read_matrix(bits: &mut Bits) -> [u8; 64] {
    let mut matrix = [0; 64];
    let mut last = 8;
    let mut is_over = false;
    for place in tables::ZIGZAG {
        if !is_over {
            match bits.read(8) as u8 {
                0 => is_over = true,
                value => last = value,
            }
        }
        matrix[usize::from(place)] = last;
    }
    matrix
}

/// `define_vop_complexity_estimation_header`. All that matters is how much of
/// it is in each picture.
fn read_complexity(bits: &mut Bits) -> [u32; 4] {
    let method = bits.read(2);
    let mut sums = [0; 4];
    // Each flag is for a field in the pictures of some types: I, P, B and S.
    let mut group = |bits: &mut Bits, fields: &[([u32; 4], u32)]| {
        if !bits.flag() {
            for (is_in, size) in fields {
                if bits.flag() {
                    for (sum, is_in) in sums.iter_mut().zip(is_in) {
                        *sum += is_in * size;
                    }
                }
            }
        }
    };
    const ALL: [u32; 4] = [1; 4];
    const NOT_I: [u32; 4] = [0, 1, 1, 1];
    group(bits, &[([1, 1, 1, 0], 8); 6]);
    group(bits, &[(ALL, 8), (NOT_I, 8), (NOT_I, 8), (ALL, 8)]);
    bits.read(1);
    group(bits, &[(ALL, 8), (ALL, 8), (ALL, 8), (ALL, 4)]);
    group(
        bits,
        &[(NOT_I, 8), (NOT_I, 8), ([0, 0, 1, 1], 8), (NOT_I, 8), (NOT_I, 8), (NOT_I, 8)],
    );
    bits.read(1);
    if method == 1 {
        group(bits, &[(ALL, 8), (NOT_I, 8)]);
    }
    sums
}

/// The version and the colour of a visual object.
pub fn read_object(data: &[u8]) -> (u32, Colour) {
    let bits = &mut Bits::new(data);
    let mut version = 1;
    if bits.flag() {
        version = bits.read(4);
        bits.read(3);
    }
    let mut colour = Colour::default();
    let is_video = bits.read(4) == 1;
    if is_video && bits.flag() {
        bits.read(3);
        colour.full_range = Some(bits.flag());
        if bits.flag() {
            colour.primaries = Colour::code(u64::from(bits.read(8)));
            colour.transfer = Colour::code(u64::from(bits.read(8)));
            colour.matrix = Colour::code(u64::from(bits.read(8)));
        }
    }
    (version.max(1), if bits.is_overrun() { Colour::default() } else { colour })
}

/// The seconds that a group header stands for.
pub fn read_group(data: &[u8]) -> Option<u32> {
    let bits = &mut Bits::new(data);
    let (hours, minutes) = (bits.read(5), bits.read(6));
    let has_marker = bits.flag();
    let seconds = bits.read(6);
    (has_marker && !bits.is_overrun()).then_some(seconds + 60 * (minutes + 60 * hours))
}

/// The program that made a stream, from its user data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Maker {
    #[default]
    Unknown,
    /// DivX 4.12 is version 412. `is_packed` says that it puts B pictures into
    /// one packet with the picture they are predicted from.
    DivX { version: u32, build: u32, is_packed: bool },
    XviD { build: u32 },
    /// FFmpeg's own encoder. Only the first versions have a build, all others
    /// count as `u32::MAX`.
    Lavc { build: u32 },
}

impl Maker {
    pub fn read(user_data: &[u8]) -> Option<Self> {
        let digits = |from: &[u8]| -> (u32, usize) {
            let count = from.iter().take(9).take_while(|byte| byte.is_ascii_digit()).count();
            (from[..count].iter().fold(0, |sum, byte| 10 * sum + u32::from(byte - b'0')), count)
        };
        if let Some(rest) = user_data.strip_prefix(b"DivX") {
            let (version, count) = digits(rest);
            let rest = &rest[count..];
            let rest = rest.strip_prefix(b"Build").or_else(|| rest.strip_prefix(b"b"))?;
            let (build, count) = digits(rest);
            return Some(Self::DivX { version, build, is_packed: rest.get(count) == Some(&b'p') });
        }
        if let Some(rest) = user_data.strip_prefix(b"XviD") {
            return Some(Self::XviD { build: digits(rest).0 });
        }
        if let Some(rest) = user_data.strip_prefix(b"FFmpeg") {
            // Such as "FFmpeg0.4.8b4684".
            let build = rest.iter().position(|&byte| byte == b'b');
            let build = build.map_or(0, |at| digits(&rest[at + 1..]).0);
            return Some(Self::Lavc { build: if build == 0 { u32::MAX } else { build } });
        }
        user_data.starts_with(b"Lavc").then_some(Self::Lavc { build: u32::MAX })
    }
}

/// Where the streams of some programs are not as the standard says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Quirks {
    /// The two parts of a point of a warped picture have no marker between
    /// them, and count the finest steps there are instead of half samples. The
    /// vector that stands for a warped macroblock is rounded towards zero.
    pub has_short_warp: bool,
    /// Predictions repeat the samples at the edge of what is shown, and not
    /// those at the edge of the last macroblock.
    pub has_narrow_edges: bool,
    pub chroma: QuarterChroma,
}

/// How chroma vectors in half samples come from luma vectors in quarter
/// samples, if a macroblock has only one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuarterChroma {
    /// The odd quarter is dropped first.
    #[default]
    Usual,
    /// Whatever is not on a half sample moves to the odd one.
    Early,
    /// To the nearest half sample, but the odd one gets more.
    Late,
}

impl Quirks {
    /// Which versions do what was found out by trying files of theirs, and what
    /// the FFmpeg program does for each version.
    pub fn of(maker: Maker) -> Self {
        let chroma = match maker {
            Maker::DivX { version: 500..=502, build: ..1814, .. } | Maker::XviD { build: 0..=1 } => {
                QuarterChroma::Early
            }
            Maker::DivX { version: 503.., build: ..1814, .. } => QuarterChroma::Late,
            _ => QuarterChroma::Usual,
        };
        Self {
            has_short_warp: matches!(maker, Maker::DivX { version: 500, build: 413, .. }),
            has_narrow_edges: matches!(
                maker,
                Maker::XviD { build: 0..=12 }
                    | Maker::DivX { version: ..500, .. }
                    | Maker::Lavc { build: ..4670 }
            ),
            chroma,
        }
    }
}

/// What a picture is predicted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureKind {
    /// Nothing.
    Intra,
    /// The one before it.
    Predicted,
    /// The one before and the one after it.
    Bidirectional,
    /// The one before it, which can also be moved as a whole.
    Sprite,
}

impl PictureKind {
    pub fn of(code: u32) -> Self {
        [Self::Intra, Self::Predicted, Self::Bidirectional, Self::Sprite][code as usize & 3]
    }
}

/// What the header of a picture says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureHeader {
    pub kind: PictureKind,
    /// Whole seconds since the time that the pictures before it have set.
    pub seconds: u32,
    /// Parts of a second after that. In a short header, the number of the
    /// picture modulo 256.
    pub ticks: u32,
    /// Whether anything follows. If not, the picture is the same as before.
    pub is_coded: bool,
    /// Whether predictions between samples are rounded down.
    pub rounds_down: bool,
    /// From this scale on, the DC of intra blocks is coded like the rest.
    pub dc_threshold: i32,
    pub top_field_first: bool,
    pub has_alternate_scan: bool,
    /// How far the corners move, for pictures with global motion.
    pub warp: [[i32; 2]; 3],
    pub scale: i32,
    /// How long vectors can be, forward and backward.
    pub f_code: [u32; 2],
    /// Which bit the macroblocks begin at.
    pub data_at: usize,
}

impl PictureHeader {
    /// Reads a header from behind its start code. `None` if it is damaged.
    pub fn read(data: &[u8], layer: &Layer, quirks: Quirks) -> Option<Self> {
        let bits = &mut Bits::new(data);
        let kind_code = bits.read(2);
        let mut header = Self {
            kind: PictureKind::of(kind_code),
            seconds: 0,
            ticks: 0,
            is_coded: true,
            rounds_down: false,
            dc_threshold: 0,
            top_field_first: true,
            has_alternate_scan: false,
            warp: [[0; 2]; 3],
            scale: 1,
            f_code: [1; 2],
            data_at: 0,
        };
        while bits.flag() {
            header.seconds += 1;
            if bits.is_overrun() {
                return None;
            }
        }
        bits.read(1);
        header.ticks = bits.read(time_bits(layer.ticks));
        bits.read(1);
        header.is_coded = bits.flag();
        if bits.is_overrun() {
            return None;
        }
        if !header.is_coded {
            return Some(header);
        }
        let is_global = layer.sprite == Sprite::Global && header.kind == PictureKind::Sprite;
        if header.kind == PictureKind::Sprite && !is_global {
            return None;
        }
        if header.kind == PictureKind::Predicted || is_global {
            header.rounds_down = bits.flag();
        }
        for _ in 0..layer.complexity_bits[kind_code as usize] {
            bits.read(1);
        }
        header.dc_threshold = tables::DC_THRESHOLDS[bits.read(3) as usize];
        if layer.is_interlaced {
            header.top_field_first = bits.flag();
            header.has_alternate_scan = bits.flag();
        }
        if is_global {
            for point in header.warp.iter_mut().take(layer.warp_points) {
                *point = read_warp(bits, quirks)?;
            }
        }
        header.scale = bits.read(5) as i32;
        if header.kind != PictureKind::Intra {
            header.f_code[0] = bits.read(3);
        }
        if header.kind == PictureKind::Bidirectional {
            header.f_code[1] = bits.read(3);
        }
        header.data_at = bits.position();
        let is_valid = header.scale != 0 && !header.f_code.contains(&0) && !bits.is_overrun();
        is_valid.then_some(header)
    }

    /// Reads a picture with a short header, whose start is in `data` as well.
    pub fn read_short(data: &[u8]) -> Option<(Self, Layer)> {
        let bits = &mut Bits::new(data);
        if bits.read(22) != 0b10_0000 {
            return None;
        }
        let number = bits.read(8);
        // A marker, a zero, and three flags for whoever shows the picture.
        if bits.read(5) >> 3 != 0b10 {
            return None;
        }
        let size = match bits.read(3) {
            1 => (128, 96),
            2 => (176, 144),
            3 => (352, 288),
            4 => (704, 576),
            5 => (1408, 1152),
            _ => return None,
        };
        let is_predicted = bits.flag();
        if bits.read(4) != 0 {
            // The optional modes of H.263, which MPEG-4 has not got.
            return None;
        }
        let scale = bits.read(5) as i32;
        bits.read(1);
        while bits.flag() {
            bits.read(8);
            if bits.is_overrun() {
                return None;
            }
        }
        let header = Self {
            kind: if is_predicted { PictureKind::Predicted } else { PictureKind::Intra },
            seconds: 0,
            ticks: number,
            is_coded: true,
            rounds_down: false,
            dc_threshold: 0,
            top_field_first: true,
            has_alternate_scan: false,
            warp: [[0; 2]; 3],
            scale,
            f_code: [1; 2],
            data_at: bits.position(),
        };
        (scale != 0 && !bits.is_overrun()).then(|| (header, Layer::short(size)))
    }
}

/// How far a corner moves, across and down.
pub fn read_warp(bits: &mut Bits, quirks: Quirks) -> Option<[i32; 2]> {
    let mut point = [0; 2];
    for (axis, part) in point.iter_mut().enumerate() {
        let (size, length) = tables::SPRITE_SIZE.find(bits.peek(12))?;
        bits.skip(length);
        *part = read_signed(bits, u32::from(size));
        if axis == 1 || !quirks.has_short_warp {
            bits.read(1);
        }
    }
    Some(point)
}

/// A number of `size` bits. Those that begin with 0 are negative.
#[inline(always)]
pub fn read_signed(bits: &mut Bits, size: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    let value = bits.read(size) as i32;
    if value >> (size - 1) != 0 { value } else { value + 1 - (1 << size) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_program_that_made_a_stream_says_what_it_gets_wrong() {
        let of = |user_data: &str| {
            let quirks = Quirks::of(Maker::read(user_data.as_bytes()).unwrap_or_default());
            (quirks.has_short_warp, quirks.has_narrow_edges, quirks.chroma)
        };
        use QuarterChroma::{Early, Late, Usual};
        assert_eq!(of("DivX412b20"), (false, true, Usual));
        assert_eq!(of("DivX500b413"), (true, false, Early));
        assert_eq!(of("DivX501b481p"), (false, false, Early));
        assert_eq!(of("DivX503Build1394p"), (false, false, Late));
        assert_eq!(of("DivX503b1814"), (false, false, Usual));
        assert_eq!(of("XviD0001"), (false, true, Early));
        assert_eq!(of("XviD0012"), (false, true, Usual));
        assert_eq!(of("XviD0050"), (false, false, Usual));
        assert_eq!(of("FFmpeg0.4.7b4669"), (false, true, Usual));
        assert_eq!(of("FFmpeg0.4.8b4676"), (false, false, Usual));
        assert_eq!(of("Lavc58.54.100"), (false, false, Usual));
        assert_eq!(of("DivX"), (false, false, Usual));
        assert_eq!(of(""), (false, false, Usual));
    }

    #[test]
    fn packed_streams_say_so() {
        let is_packed = |user_data: &[u8]| {
            matches!(Maker::read(user_data), Some(Maker::DivX { is_packed: true, .. }))
        };
        assert!(is_packed(b"DivX503b1393p"));
        assert!(!is_packed(b"DivX503b1393"));
    }
}
