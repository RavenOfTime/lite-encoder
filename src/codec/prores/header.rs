//! What stands in front of the coefficients (RDD 36, 5.1 to 5.3): the headers of
//! a frame, of its one or two pictures and of each slice.

use crate::media::Colour;
use crate::Error;

/// How the lines of a frame were taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scan {
    Progressive,
    /// Two fields, each a picture of its own; the upper one was first.
    TopFirst,
    BottomFirst,
}

/// The weights of the 64 frequencies, row by row.
pub type Matrix = [u8; 64];

/// The weights if the frame has none of its own.
pub const FLAT: Matrix = [4; 64];

/// The largest macroblocks in a slice, as a power of two.
pub const MOST_IN_SLICE: u32 = 3;

/// The header of a frame, with what a decoder needs of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameHeader {
    pub width: u32,
    pub height: u32,
    /// Whether chroma is 4:4:4, and not 4:2:2.
    pub is_444: bool,
    pub scan: Scan,
    pub colour: Colour,
    /// How many bits a sample of alpha has, 0 without any.
    pub alpha_bits: u8,
    pub luma: Matrix,
    pub chroma: Matrix,
}

fn damaged(what: &str) -> Error {
    Error::Decode(format!("the ProRes {what} is damaged"))
}

impl FrameHeader {
    /// The header of the frame in `data`, and where the first picture begins.
    pub fn read(data: &[u8]) -> Result<(FrameHeader, usize), Error> {
        let bad = || damaged("frame header");
        if data.get(4..8) != Some(b"icpf") {
            return Err(Error::Decode("this is not a ProRes frame".into()));
        }
        let header = &data[8..];
        let size = usize::from(u16::from_be_bytes([*header.first().ok_or_else(bad)?, *header.get(1).ok_or_else(bad)?]));
        let header = header.get(..size).filter(|_| size >= 20).ok_or_else(bad)?;
        let version = header[3];
        if version > 1 {
            return Err(Error::Decode(format!("ProRes has no bitstream version {version}")));
        }
        let number = |at: usize| u32::from(u16::from_be_bytes([header[at], header[at + 1]]));
        let (width, height) = (number(8), number(10));
        let is_444 = match header[12] >> 6 {
            2 => false,
            3 => true,
            _ => return Err(bad()),
        };
        let scan = match header[12] >> 2 & 3 {
            0 => Scan::Progressive,
            1 => Scan::TopFirst,
            2 => Scan::BottomFirst,
            _ => return Err(bad()),
        };
        let alpha_bits = match header[17] & 15 {
            0 => 0,
            1 => 8,
            2 => 16,
            _ => return Err(bad()),
        };
        if width == 0 || height == 0 {
            return Err(bad());
        }
        // 0 is one more way to say that nothing is known.
        let code = |at: usize| if header[at] == 0 { Colour::UNSPECIFIED } else { header[at] };
        let colour = Colour { primaries: code(14), transfer: code(15), matrix: code(16), full_range: None };

        let mut rest = &header[20..];
        let mut matrix = |is_there: bool, usual: Matrix| -> Result<Matrix, Error> {
            if !is_there {
                return Ok(usual);
            }
            let (own, behind) = rest.split_first_chunk::<64>().ok_or_else(bad)?;
            rest = behind;
            // Encoders keep to 2 to 63; nothing breaks with others but 0.
            if own.contains(&0) { Err(bad()) } else { Ok(*own) }
        };
        let luma = matrix(header[19] & 2 != 0, FLAT)?;
        let chroma = matrix(header[19] & 1 != 0, luma)?;
        let header = FrameHeader { width, height, is_444, scan, colour, alpha_bits, luma, chroma };
        Ok((header, 8 + size))
    }

    /// The header, with room for the size of the frame in front of it, as
    /// [`FrameHeader::read`] takes it.
    pub fn write(&self) -> Vec<u8> {
        let mut out = vec![0; 4];
        out.extend(b"icpf");
        // The size, and the version, which is 0 if the oldest decoders can read it.
        let version = u8::from(self.is_444 || self.alpha_bits != 0);
        out.extend((20u16 + 2 * 64).to_be_bytes());
        out.extend([0, version]);
        out.extend(b"lite");
        out.extend((self.width as u16).to_be_bytes());
        out.extend((self.height as u16).to_be_bytes());
        let scan = match self.scan {
            Scan::Progressive => 0,
            Scan::TopFirst => 1,
            Scan::BottomFirst => 2,
        };
        // Neither the shape of the picture nor the frame rate, which the
        // container has.
        out.extend([(2 + u8::from(self.is_444)) << 6 | scan << 2, 0]);
        out.extend([self.colour.primaries, self.colour.transfer, self.colour.matrix]);
        out.extend([self.alpha_bits / 8, 0, 3]);
        out.extend(self.luma);
        out.extend(self.chroma);
        out
    }

    /// The heights of the pictures in the order of the file, and the line of the
    /// frame that each begins with.
    pub fn pictures(&self) -> ([(u32, u32); 2], usize) {
        let (top, bottom) = ((self.height.div_ceil(2), 0), (self.height / 2, 1));
        match self.scan {
            Scan::Progressive => ([(self.height, 0); 2], 1),
            Scan::TopFirst => ([top, bottom], 2),
            Scan::BottomFirst => ([bottom, top], 2),
        }
    }
}

/// Where the slices of a picture are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slices {
    /// Macroblocks of a full slice, as a power of two.
    pub log2_size: u32,
    pub per_row: usize,
    /// Where each slice begins in the frame, and at last where the last one ends.
    pub starts: Vec<usize>,
}

/// How many slices there are in a row of `width` macroblocks: as many full ones
/// as fit, then halves of those, and so on.
pub fn slices_per_row(width: usize, log2_size: u32) -> usize {
    (width >> log2_size) + (width & ((1 << log2_size) - 1)).count_ones() as usize
}

/// The first macroblock of the slice at `index` in a row, and how many it has, as
/// a power of two.
pub fn slice_in_row(width: usize, log2_size: u32, index: usize) -> (usize, u32) {
    let full = width >> log2_size;
    if index < full {
        return (index << log2_size, log2_size);
    }
    let mut start = full << log2_size;
    let mut rest = width - start;
    for _ in full..index {
        let size = 1 << rest.ilog2();
        start += size;
        rest -= size;
    }
    (start, rest.ilog2())
}

/// A picture is damaged where its header is; a slice that ends behind the data is
/// left to the slice.
impl Slices {
    /// Reads the picture that begins at `at` and returns its slices and its end.
    pub fn read(data: &[u8], at: usize, (width, height): (usize, usize)) -> Result<(Slices, usize), Error> {
        let bad = || damaged("picture header");
        let header = data.get(at..at + 8).ok_or_else(bad)?;
        let header_size = usize::from(header[0] >> 3);
        let size = u32::from_be_bytes([header[1], header[2], header[3], header[4]]) as usize;
        let log2_size = u32::from(header[7] >> 4 & 3);
        let per_row = slices_per_row(width, log2_size);
        let table = at + header_size;
        let count = per_row * height;
        let sizes = data.get(table..table + 2 * count).filter(|_| header_size >= 8).ok_or_else(bad)?;
        let mut end = table + 2 * count;
        let mut starts = Vec::with_capacity(count + 1);
        starts.push(end);
        starts.extend(sizes.as_chunks::<2>().0.iter().map(|&size| {
            end += usize::from(u16::from_be_bytes(size));
            end
        }));
        Ok((Slices { log2_size, per_row, starts }, at + size))
    }
}

/// The coefficients of one slice, still coded, and how coarse they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slice<'a> {
    pub scale: u32,
    /// Those of Y, Cb and Cr.
    pub planes: [&'a [u8]; 3],
}

impl<'a> Slice<'a> {
    /// `None` if it is damaged. Alpha is left out; it stands behind the others.
    pub fn read(data: &'a [u8], has_alpha: bool) -> Option<Slice<'a>> {
        let header_size = usize::from(data.first()? >> 3);
        let number = |at: usize| Some(usize::from(u16::from_be_bytes([*data.get(at)?, *data.get(at + 1)?])));
        let (luma, cb) = (number(2)?, number(4)?);
        let (at, needed) = (header_size, if has_alpha { 8 } else { 6 });
        let rest = data.get(at..).filter(|_| header_size >= needed)?;
        let (luma, rest) = rest.split_at_checked(luma)?;
        let (cb, rest) = rest.split_at_checked(cb)?;
        let cr = if has_alpha { rest.get(..number(6)?)? } else { rest };
        Some(Slice { scale: scale(data[1])?, planes: [luma, cb, cr] })
    }
}

/// How much coarser an index makes the coefficients.
pub fn scale(index: u8) -> Option<u32> {
    match u32::from(index) {
        index @ 1..=128 => Some(index),
        index @ 129..=224 => Some(128 + 4 * (index - 128)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_get_smaller_at_the_end_of_a_row() {
        // The example of the standard: 45 macroblocks are 5 times 8, 4 and 1.
        assert_eq!(slices_per_row(45, 3), 7);
        let row: Vec<_> = (0..7).map(|i| slice_in_row(45, 3, i)).collect();
        assert_eq!(row, [(0, 3), (8, 3), (16, 3), (24, 3), (32, 3), (40, 2), (44, 0)]);
        for log2_size in 0..4 {
            for width in 1..50 {
                let mut end = 0;
                for i in 0..slices_per_row(width, log2_size) {
                    let (start, log2) = slice_in_row(width, log2_size, i);
                    assert!(start == end && log2 <= log2_size);
                    end += 1 << log2;
                }
                assert_eq!(end, width);
            }
        }
    }

    #[test]
    fn a_frame_header_is_read_as_it_was_written() {
        let mut luma = FLAT;
        luma[63] = 63;
        let header = FrameHeader {
            width: 1919,
            height: 1079,
            is_444: false,
            scan: Scan::Progressive,
            colour: Colour { primaries: 9, transfer: 16, matrix: 9, full_range: None },
            alpha_bits: 0,
            luma,
            chroma: [2; 64],
        };
        let rich = FrameHeader { is_444: true, scan: Scan::BottomFirst, alpha_bits: 16, ..header.clone() };
        for header in [header.clone(), rich] {
            let data = header.write();
            assert_eq!(FrameHeader::read(&data).unwrap(), (header, data.len()));
            for length in 0..data.len() {
                assert!(FrameHeader::read(&data[..length]).is_err());
            }
        }
        let mut data = header.write();
        assert_eq!(header.pictures(), ([(1079, 0); 2], 1));
        data[11] = 2;
        assert!(FrameHeader::read(&data).is_err());
    }

    #[test]
    fn fields_share_the_lines() {
        let (header, _) = FrameHeader::read(
            &FrameHeader {
                width: 16,
                height: 33,
                is_444: false,
                scan: Scan::TopFirst,
                colour: Colour::default(),
                alpha_bits: 0,
                luma: FLAT,
                chroma: FLAT,
            }
            .write(),
        )
        .unwrap();
        assert_eq!(header.pictures(), ([(17, 0), (16, 1)], 2));
        let header = FrameHeader { scan: Scan::BottomFirst, ..header };
        assert_eq!(header.pictures(), ([(16, 1), (17, 0)], 2));
    }

    #[test]
    fn slices_that_do_not_fit_are_damaged() {
        let slice = [6 << 3, 129, 0, 2, 0, 1, 10, 11, 20, 30];
        let read = Slice::read(&slice, false).unwrap();
        assert_eq!((read.scale, read.planes), (132, [&[10, 11][..], &[20], &[30]]));
        assert!(Slice::read(&slice[..8], false).is_none());
        assert!(Slice::read(&slice, true).is_none());
        let with_alpha = [8 << 3, 224, 0, 1, 0, 1, 0, 1, 1, 2, 3, 4];
        let read = Slice::read(&with_alpha, true).unwrap();
        assert_eq!((read.scale, read.planes), (512, [&[1][..], &[2], &[3]]));
        assert_eq!([0, 1, 128, 225].map(scale), [None, Some(1), Some(128), None]);
    }
}
