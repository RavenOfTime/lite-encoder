//! Everything before the slices: ITU-T H.262, 6.2.2 to 6.2.3 and 6.3.3 to
//! 6.3.12.

use super::bits::Bits;
use super::tables;
use super::units::units;
use crate::media::{Colour, PixelAspect};

/// The last byte of a start code.
pub mod start {
    pub const PICTURE: u8 = 0x00;
    pub const FIRST_SLICE: u8 = 0x01;
    pub const LAST_SLICE: u8 = 0xaf;
    pub const USER_DATA: u8 = 0xb2;
    pub const SEQUENCE: u8 = 0xb3;
    pub const EXTENSION: u8 = 0xb5;
    pub const SEQUENCE_END: u8 = 0xb7;
    pub const GROUP: u8 = 0xb8;
}

/// The first four bits of an extension.
pub mod extension {
    pub const SEQUENCE: u32 = 1;
    pub const SEQUENCE_DISPLAY: u32 = 2;
    pub const QUANT_MATRIX: u32 = 3;
    pub const SEQUENCE_SCALABLE: u32 = 5;
    pub const PICTURE_CODING: u32 = 8;
}

/// The matrices the levels of a block are multiplied by, each by row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matrices {
    /// For intra blocks: of luma, and of chroma.
    pub intra: [[u8; 64]; 2],
    /// For all others.
    pub other: [[u8; 64]; 2],
}

impl Default for Matrices {
    fn default() -> Self {
        Self { intra: [tables::INTRA_MATRIX; 2], other: [tables::OTHER_MATRIX; 2] }
    }
}

impl Matrices {
    /// Reads the two matrices that a sequence header can have, and an
    /// extension too. They count for chroma as well, until it gets its own.
    fn read_both(&mut self, bits: &mut Bits) {
        if let Some(matrix) = read_matrix(bits) {
            self.intra = [matrix; 2];
        }
        if let Some(matrix) = read_matrix(bits) {
            self.other = [matrix; 2];
        }
    }

    /// Reads a quant matrix extension behind its identifier.
    pub fn read_extension(&mut self, bits: &mut Bits) {
        let mut new = self.clone();
        new.read_both(bits);
        if let Some(matrix) = read_matrix(bits) {
            new.intra[1] = matrix;
        }
        if let Some(matrix) = read_matrix(bits) {
            new.other[1] = matrix;
        }
        if !bits.is_overrun() {
            *self = new;
        }
    }
}

/// A flag, and a matrix behind it if it is set.
fn read_matrix(bits: &mut Bits) -> Option<[u8; 64]> {
    bits.flag().then(|| {
        let mut matrix = [0; 64];
        for place in tables::ZIGZAG {
            matrix[usize::from(place)] = bits.read(8) as u8;
        }
        matrix
    })
}

/// A sequence header with its extensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sequence {
    /// Whether there was no sequence extension.
    pub is_mpeg1: bool,
    pub width: u32,
    pub height: u32,
    aspect_code: u32,
    rate_code: u32,
    /// The rate is multiplied by the first and divided by the second.
    rate_extension: (u32, u32),
    pub bit_rate: u64,
    /// Whether all pictures are frames without fields.
    pub is_progressive: bool,
    /// 1 is 4:2:0, 2 is 4:2:2 and 3 is 4:4:4.
    pub chroma_format: u32,
    /// Whether no picture has to wait for one that is shown before it.
    pub low_delay: bool,
    pub colour: Colour,
    /// The part of the screen that the aspect ratio is meant for.
    display_size: Option<(u32, u32)>,
    pub is_scalable: bool,
    pub matrices: Matrices,
}

impl Sequence {
    /// The first sequence header in `data` with its extensions.
    pub fn find(data: &[u8]) -> Option<Self> {
        let mut found: Option<Self> = None;
        for unit in units(data) {
            match (unit.code, &mut found) {
                (start::SEQUENCE, None) => found = Self::read(&data[unit.start..unit.end]),
                (start::EXTENSION, Some(sequence)) => sequence.extend(&data[unit.start..unit.end]),
                (start::USER_DATA, _) | (_, None) => {}
                _ => break,
            }
        }
        found
    }

    /// Reads a sequence header behind its start code. `None` if it is cut off
    /// or has no size.
    pub fn read(data: &[u8]) -> Option<Self> {
        let mut bits = Bits::new(data);
        let width = bits.read(12);
        let height = bits.read(12);
        let aspect_code = bits.read(4);
        let rate_code = bits.read(4);
        let bit_rate = 400 * u64::from(bits.read(18));
        bits.read(1 + 10 + 1);
        let mut matrices = Matrices::default();
        matrices.read_both(&mut bits);
        (!bits.is_overrun() && width > 0 && height > 0).then_some(Self {
            is_mpeg1: true,
            width,
            height,
            aspect_code,
            rate_code,
            rate_extension: (1, 1),
            bit_rate,
            is_progressive: true,
            chroma_format: 1,
            low_delay: false,
            colour: Colour::default(),
            display_size: None,
            is_scalable: false,
            matrices,
        })
    }

    /// Reads an extension that follows the header, behind its start code.
    pub fn extend(&mut self, data: &[u8]) {
        let mut bits = Bits::new(data);
        match bits.read(4) {
            extension::SEQUENCE => self.read_extension(bits),
            extension::SEQUENCE_DISPLAY => self.read_display(bits),
            extension::SEQUENCE_SCALABLE => self.is_scalable = true,
            _ => {}
        }
    }

    fn read_extension(&mut self, mut bits: Bits) {
        let _profile_and_level = bits.read(8);
        let is_progressive = bits.flag();
        let chroma_format = bits.read(2);
        let (width, height) = (bits.read(2), bits.read(2));
        let bit_rate = bits.read(12);
        let _marker_and_buffer_size = bits.read(9);
        let low_delay = bits.flag();
        let rate_extension = (bits.read(2) + 1, bits.read(5) + 1);
        if bits.is_overrun() || !self.is_mpeg1 {
            return;
        }
        self.is_mpeg1 = false;
        self.is_progressive = is_progressive;
        self.chroma_format = chroma_format;
        self.width |= width << 12;
        self.height |= height << 12;
        self.bit_rate += 400 * (u64::from(bit_rate) << 18);
        self.low_delay = low_delay;
        self.rate_extension = rate_extension;
    }

    fn read_display(&mut self, mut bits: Bits) {
        let _video_format = bits.read(3);
        let colour = if bits.flag() {
            // The numbers are those that H.264 and all others use.
            let mut code = || Colour::code(bits.read(8).into());
            Colour { primaries: code(), transfer: code(), matrix: code(), full_range: None }
        } else {
            Colour::default()
        };
        let width = bits.read(14);
        bits.read(1);
        let height = bits.read(14);
        if !bits.is_overrun() {
            self.colour = colour;
            self.display_size = (width > 0 && height > 0).then_some((width, height));
        }
    }

    /// Frames a second as a fraction, Table 6-4. `None` for a code that means
    /// nothing.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        let (rate, scale) = match self.rate_code {
            1 => (24000, 1001),
            2 => (24, 1),
            3 => (25, 1),
            4 => (30000, 1001),
            5 => (30, 1),
            6 => (50, 1),
            7 => (60000, 1001),
            8 => (60, 1),
            _ => return None,
        };
        let (more, less) = self.rate_extension;
        Some((rate * more, scale * less))
    }

    /// The shape of a pixel.
    pub fn pixel_aspect(&self) -> PixelAspect {
        let aspect = if self.is_mpeg1 {
            // The height of a pixel for a width of 10,000, ISO/IEC 11172-2,
            // 2.4.3.2.
            const HEIGHTS: [u64; 15] = [
                0, 10000, 6735, 7031, 7615, 8055, 8437, 8935, 9157, 9815, 10255, 10695, 10950, 11575,
                12015,
            ];
            let height = HEIGHTS.get(self.aspect_code as usize).copied().unwrap_or(0);
            PixelAspect::new(10000, height)
        } else {
            // Table 6-3 has the shape of the whole screen.
            let shape = match self.aspect_code {
                2 => (4, 3),
                3 => (16, 9),
                4 => (221, 100),
                _ => return PixelAspect::SQUARE,
            };
            let (width, height) = self.display_size.unwrap_or((self.width, self.height));
            PixelAspect::new(shape.0 * u64::from(height), shape.1 * u64::from(width))
        };
        aspect.unwrap_or_default()
    }

    /// How many macroblocks a frame has, across and down.
    pub fn size_in_macroblocks(&self) -> (usize, usize) {
        let (width, height) = (self.width as usize, self.height as usize);
        let rows = if self.is_progressive {
            height.div_ceil(16)
        } else {
            // Each field is made of whole macroblocks.
            2 * height.div_ceil(32)
        };
        (width.div_ceil(16), rows)
    }

    /// Whether pictures of `self` can be predicted from pictures of `other`.
    pub fn has_format_of(&self, other: &Self) -> bool {
        (self.width, self.height, self.is_progressive, self.chroma_format, self.is_mpeg1)
            == (other.width, other.height, other.is_progressive, other.chroma_format, other.is_mpeg1)
    }
}

/// What a picture is predicted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureKind {
    Intra,
    /// From the picture before it.
    Predicted,
    /// From the one before and the one after it. Nothing is predicted from it.
    Bidirectional,
    /// Only the mean of every block, for searching. Only in MPEG-1.
    DcOnly,
}

/// Which lines a picture has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Structure {
    /// One field: 0 has lines 0, 2, 4 and so on, 1 the others.
    Field(usize),
    Frame,
}

/// A picture header with its coding extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureHeader {
    pub is_mpeg1: bool,
    pub temporal_reference: u32,
    pub kind: PictureKind,
    /// Whether vectors count whole samples: forward and backward.
    pub is_full_pel: [bool; 2],
    /// The range of the vectors: forward and backward, each across and down.
    pub f_code: [[u8; 2]; 2],
    /// How many bits the DC has more than 8.
    pub dc_precision: u32,
    pub structure: Structure,
    pub top_field_first: bool,
    /// Whether no macroblock uses fields.
    pub is_frame_only: bool,
    pub has_concealment_vectors: bool,
    pub has_non_linear_scale: bool,
    pub has_intra_codes: bool,
    pub has_alternate_scan: bool,
    pub repeat_first_field: bool,
    /// Whether both fields are of the same moment.
    pub is_progressive: bool,
}

impl PictureHeader {
    /// Reads a picture header behind its start code. `None` if it is cut off or
    /// of a kind that does not exist.
    pub fn read(data: &[u8]) -> Option<Self> {
        let mut bits = Bits::new(data);
        let temporal_reference = bits.read(10);
        let kind = match bits.read(3) {
            1 => PictureKind::Intra,
            2 => PictureKind::Predicted,
            3 => PictureKind::Bidirectional,
            4 => PictureKind::DcOnly,
            _ => return None,
        };
        let _buffer_delay = bits.read(16);
        let mut is_full_pel = [false; 2];
        let mut f_code = [[1; 2]; 2];
        let directions = match kind {
            PictureKind::Predicted => 1,
            PictureKind::Bidirectional => 2,
            PictureKind::Intra | PictureKind::DcOnly => 0,
        };
        for direction in 0..directions {
            is_full_pel[direction] = bits.flag();
            f_code[direction] = [bits.read(3) as u8; 2];
        }
        (!bits.is_overrun()).then_some(Self {
            is_mpeg1: true,
            temporal_reference,
            kind,
            is_full_pel,
            f_code,
            dc_precision: 0,
            structure: Structure::Frame,
            top_field_first: true,
            is_frame_only: true,
            has_concealment_vectors: false,
            has_non_linear_scale: false,
            has_intra_codes: false,
            has_alternate_scan: false,
            repeat_first_field: false,
            is_progressive: true,
        })
    }

    /// Reads a picture coding extension behind its identifier.
    pub fn read_extension(&mut self, bits: &mut Bits) {
        let mut code = || bits.read(4) as u8;
        let f_code = [[code(), code()], [code(), code()]];
        let dc_precision = bits.read(2);
        let structure = match bits.read(2) {
            1 => Structure::Field(0),
            2 => Structure::Field(1),
            _ => Structure::Frame,
        };
        let mut flag = || bits.flag();
        let new = Self {
            is_mpeg1: false,
            is_full_pel: [false; 2],
            f_code,
            dc_precision,
            structure,
            top_field_first: flag(),
            is_frame_only: flag(),
            has_concealment_vectors: flag(),
            has_non_linear_scale: flag(),
            has_intra_codes: flag(),
            has_alternate_scan: flag(),
            repeat_first_field: flag(),
            is_progressive: {
                let _chroma_420_type = flag();
                flag()
            },
            ..self.clone()
        };
        if !bits.is_overrun() {
            *self = new;
        }
    }

    pub fn is_reference(&self) -> bool {
        matches!(self.kind, PictureKind::Intra | PictureKind::Predicted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers with their lengths in bits, packed into bytes.
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        for &(value, count) in fields {
            bits.extend((0..count).rev().map(|bit| value >> bit & 1 != 0));
        }
        bits.chunks(8)
            .map(|byte| byte.iter().enumerate().fold(0, |sum, (i, &bit)| sum | u8::from(bit) << (7 - i)))
            .collect()
    }

    fn sequence(size: (u32, u32), aspect: u32, rate: u32) -> Sequence {
        let header = [(size.0, 12), (size.1, 12), (aspect, 4), (rate, 4), (1, 18), (1, 1), (0, 13)];
        Sequence::read(&pack(&header)).unwrap()
    }

    #[test]
    fn a_dvd_header_and_its_extensions() {
        let mut dvd = sequence((720, 576), 3, 3);
        assert!(dvd.is_mpeg1);
        assert_eq!(dvd.size_in_macroblocks(), (45, 36));
        let extension = [
            (1, 4), (0x48, 8), (0, 1), (1, 2), (0, 4), (0, 12), (1, 1), (0, 8), (0, 1), (0, 2), (0, 5),
        ];
        dvd.extend(&pack(&extension));
        assert!(!dvd.is_mpeg1 && !dvd.is_progressive && !dvd.low_delay);
        assert_eq!(dvd.frame_rate(), Some((25, 1)));
        assert_eq!(dvd.pixel_aspect(), PixelAspect::new(64, 45).unwrap());
        let display = [
            (2, 4), (1, 3), (1, 1), (5, 8), (6, 8), (4, 8), (540, 14), (1, 1), (576, 14),
        ];
        dvd.extend(&pack(&display));
        let colour = Colour { primaries: 5, transfer: 6, matrix: 4, full_range: None };
        assert_eq!(dvd.colour, colour);
        // The shape is that of the 540 samples that a narrow screen shows.
        assert_eq!(dvd.pixel_aspect(), PixelAspect::new(16 * 576, 9 * 540).unwrap());
        // A second extension is not for this header.
        dvd.extend(&pack(&[(1, 4), (0x48, 8), (1, 1), (3, 2), (0xf, 4), (0, 30)]));
        assert_eq!((dvd.width, dvd.chroma_format), (720, 1));
    }

    #[test]
    fn large_sizes_and_other_rates() {
        let mut large = sequence((4095, 100), 1, 5);
        let extension = [
            (1, 4), (0x44, 8), (0, 1), (2, 2), (2, 2), (1, 2), (0, 12), (1, 1), (0, 8), (1, 1), (1, 2), (2, 5),
        ];
        large.extend(&pack(&extension));
        assert_eq!((large.width, large.height), (4095 + 2 * 4096, 100 + 4096));
        // Whole macroblocks for each field.
        assert_eq!(large.size_in_macroblocks(), (768, 2 * 132));
        assert_eq!(large.frame_rate(), Some((60, 3)));
        assert!(large.low_delay);
        assert_eq!(large.pixel_aspect(), PixelAspect::SQUARE);
    }

    #[test]
    fn mpeg_1_gives_the_shape_of_a_pixel() {
        let video = sequence((352, 288), 8, 3);
        assert_eq!(video.pixel_aspect(), PixelAspect::new(10000, 9157).unwrap());
        assert_eq!(sequence((352, 288), 15, 9).pixel_aspect(), PixelAspect::SQUARE);
        assert_eq!(sequence((352, 288), 1, 9).frame_rate(), None);
        assert!(Sequence::read(&pack(&[(352, 12), (288, 12)])).is_none());
        assert!(Sequence::read(&[0; 20]).is_none());
    }

    #[test]
    fn matrices_count_for_chroma_until_it_has_its_own() {
        let mut matrices = Matrices::default();
        let ones: Vec<(u32, u32)> = std::iter::repeat_n((1, 8), 64).collect();
        let first = [&[(1, 1)][..], &ones, &[(0, 1), (0, 1), (1, 1)], &ones].concat();
        matrices.read_extension(&mut Bits::new(&pack(&first)));
        assert_eq!(matrices.intra, [[1; 64]; 2]);
        assert_eq!(matrices.other, [[16; 64], [1; 64]]);
        // One that is cut off changes nothing.
        let before = matrices.clone();
        matrices.read_extension(&mut Bits::new(&[0xff; 40]));
        assert_eq!(matrices, before);
        // Matrices are sent in the order of the first scan.
        let counted: Vec<(u32, u32)> = (1..=64).map(|i| (i, 8)).collect();
        matrices.read_extension(&mut Bits::new(&pack(&[&[(1, 1)][..], &counted[..62]].concat())));
        assert_eq!(matrices, before);
        let whole = [&[(1, 1)][..], &counted, &[(0, 3)]].concat();
        matrices.read_extension(&mut Bits::new(&pack(&whole)));
        assert_eq!(matrices.intra[0][..3], [1, 2, 6]);
        assert_eq!(matrices.intra[0][8..10], [3, 5]);
    }
}
