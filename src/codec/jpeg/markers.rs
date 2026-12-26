//! The marker segments of a JPEG file (Annex B), and what other
//! specifications put into the application segments.

use super::huffman::DecodeTable;
use super::tables::{HuffmanSpec, AC_CHROMA, AC_LUMA, DC_CHROMA, DC_LUMA};
use crate::filter::MAX_SIDE;

/// The second byte of each marker (table B.1).
pub(super) mod marker {
    pub const SOF0: u8 = 0xC0;
    pub const SOF2: u8 = 0xC2;
    pub const DHT: u8 = 0xC4;
    pub const RST0: u8 = 0xD0;
    pub const RST7: u8 = 0xD7;
    pub const SOI: u8 = 0xD8;
    pub const EOI: u8 = 0xD9;
    pub const SOS: u8 = 0xDA;
    pub const DQT: u8 = 0xDB;
    pub const DNL: u8 = 0xDC;
    pub const DRI: u8 = 0xDD;
    pub const APP0: u8 = 0xE0;
    pub const APP1: u8 = 0xE1;
    pub const APP2: u8 = 0xE2;
    pub const APP14: u8 = 0xEE;
}

/// What went wrong, in words. The caller knows whether it is an error or only
/// the end of what can be read.
pub(super) type Parsed<T> = std::result::Result<T, String>;

/// One marker and the parameters of its segment, if it has any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Segment<'a> {
    pub marker: u8,
    pub data: &'a [u8],
}

/// Goes from marker to marker.
#[derive(Debug, Clone)]
pub(super) struct Markers<'a> {
    pub data: &'a [u8],
    pub at: usize,
}

impl<'a> Markers<'a> {
    /// The next marker segment, or nothing at the end. Bytes that belong to no
    /// segment are passed over.
    pub fn next_segment(&mut self) -> Parsed<Option<Segment<'a>>> {
        let rest = &self.data[self.at..];
        let Some(found) = rest.windows(2).position(|pair| is_marker([pair[0], pair[1]])) else {
            self.at = self.data.len();
            return Ok(None);
        };
        self.at += found + 2;
        let marker = rest[found + 1];
        // TEM, the restarts, SOI and EOI stand alone.
        if marker == 0x01 || (marker::RST0..=marker::EOI).contains(&marker) {
            return Ok(Some(Segment { marker, data: &[] }));
        }
        let rest = &self.data[self.at..];
        let length = rest.first_chunk().map(|&length| usize::from(u16::from_be_bytes(length)));
        let data = length.and_then(|length| rest.get(2..length));
        let data = data.ok_or_else(|| format!("the segment of marker {marker:02X} is cut off"))?;
        self.at += 2 + data.len();
        Ok(Some(Segment { marker, data }))
    }
}

/// Clause B.1.1.2: 0xFF and then neither a stuffed 0 nor a fill byte.
fn is_marker(pair: [u8; 2]) -> bool {
    pair[0] == 0xFF && !matches!(pair[1], 0 | 0xFF)
}

/// One component of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FrameComponent {
    pub id: u8,
    /// Sampling factors across and down, 1 to 4.
    pub across: usize,
    pub down: usize,
    pub quantisers: usize,
}

/// A frame header (clause B.2.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FrameHeader {
    pub is_progressive: bool,
    pub width: usize,
    /// 0 when a DNL segment says it after the first scan.
    pub height: usize,
    pub components: Vec<FrameComponent>,
}

impl FrameHeader {
    pub fn parse(marker: u8, data: &[u8]) -> Parsed<FrameHeader> {
        let kind = match marker {
            marker::SOF0..=marker::SOF2 => "",
            0xC3 | 0xC7 | 0xCB | 0xCF => "lossless",
            0xC5 | 0xC6 | 0xCD | 0xCE => "hierarchical",
            _ => "arithmetic-coded",
        };
        if !kind.is_empty() {
            return Err(format!("{kind} JPEG is not supported"));
        }
        let (header, list) = data.split_first_chunk::<6>().ok_or("a frame header is too short")?;
        let &[precision, y1, y0, x1, x0, count] = header;
        if precision != 8 {
            return Err(format!("JPEG with {precision}-bit samples is not supported"));
        }
        let width = usize::from(u16::from_be_bytes([x1, x0]));
        let height = usize::from(u16::from_be_bytes([y1, y0]));
        check_size(width, height.max(1))?;
        if !matches!(count, 1 | 3 | 4) {
            return Err(format!("a JPEG with {count} components"));
        }
        if list.len() != 3 * usize::from(count) {
            return Err("a frame header has the wrong length".into());
        }
        let mut components = Vec::new();
        for &[id, factors, quantisers] in list.as_chunks::<3>().0 {
            let (across, down) = (usize::from(factors >> 4), usize::from(factors & 15));
            if !(1..=4).contains(&across) || !(1..=4).contains(&down) || quantisers > 3 {
                return Err(format!("component {id} has impossible parameters"));
            }
            if components.iter().any(|other: &FrameComponent| other.id == id) {
                return Err(format!("two components are called {id}"));
            }
            components.push(FrameComponent {
                id,
                across,
                down,
                quantisers: usize::from(quantisers),
            });
        }
        let is_progressive = marker == marker::SOF2;
        Ok(FrameHeader { is_progressive, width, height, components })
    }
}

/// Refuse a size that no picture has.
pub(super) fn check_size(width: usize, height: usize) -> Parsed<()> {
    let sides = 1..=MAX_SIDE as usize;
    if sides.contains(&width) && sides.contains(&height) {
        return Ok(());
    }
    Err(format!("a {width}x{height} picture; each side must be 1 to {MAX_SIDE}"))
}

/// One component of a scan: its place in the frame, and its tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ScanComponent {
    pub index: usize,
    pub dc: usize,
    pub ac: usize,
}

/// A scan header (clause B.2.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ScanHeader {
    pub components: Vec<ScanComponent>,
    /// The first and the last coefficient, in zig-zag order.
    pub first: usize,
    pub last: usize,
    /// The bit position of the scan before this one for the same
    /// coefficients, and of this one.
    pub high: u32,
    pub low: u32,
}

impl ScanHeader {
    pub fn parse(data: &[u8], frame: &FrameHeader) -> Parsed<ScanHeader> {
        let short = "a scan header has the wrong length";
        let (&count, rest) = data.split_first().ok_or(short)?;
        let (list, end) = rest.split_at_checked(2 * usize::from(count)).ok_or(short)?;
        let &[first, last, bits] = end.first_chunk().ok_or(short)?;
        let mut components: Vec<ScanComponent> = Vec::new();
        for &[id, tables] in list.as_chunks::<2>().0 {
            let index = frame.components.iter().position(|component| component.id == id);
            let index = index.ok_or_else(|| format!("a scan of the unknown component {id}"))?;
            let (dc, ac) = (usize::from(tables >> 4), usize::from(tables & 15));
            let is_double = components.iter().any(|other| other.index == index);
            if is_double || dc > 3 || ac > 3 {
                return Err("a scan header is damaged".into());
            }
            components.push(ScanComponent { index, dc, ac });
        }
        if components.is_empty() {
            return Err("a scan without components".into());
        }
        let (first, last) = (usize::from(first), usize::from(last));
        let (high, low) = (u32::from(bits >> 4), u32::from(bits & 15));
        if !frame.is_progressive {
            // Some files have other numbers here, which mean nothing.
            return Ok(ScanHeader { components, first: 0, last: 63, high: 0, low: 0 });
        }
        // Clause G.1.1.1: coefficient 0 comes in scans of its own, the others
        // for one component at a time, and each bit after the first scan by
        // itself.
        let is_band = if first == 0 { last == 0 } else { last >= first && components.len() == 1 };
        if !is_band || last > 63 || low > 13 || (high != 0 && high != low + 1) {
            return Err("a scan header has impossible parameters".into());
        }
        Ok(ScanHeader { components, first, last, high, low })
    }
}

/// The tables that stay until a file defines them anew.
#[derive(Debug, Clone)]
pub(super) struct Tables {
    /// In zig-zag order.
    pub quantisers: [Option<[u16; 64]>; 4],
    pub dc: [Option<DecodeTable>; 4],
    pub ac: [Option<DecodeTable>; 4],
    /// Units between two restarts, or 0 for none.
    pub restart_interval: usize,
}

impl Default for Tables {
    /// The Huffman tables of clause K.3, which files leave out that count on
    /// everybody having them. Pictures in AVI files do.
    fn default() -> Self {
        let pair = |luma, chroma| {
            [DecodeTable::new(luma), DecodeTable::new(chroma), None, None]
        };
        Tables {
            quantisers: [None; 4],
            dc: pair(DC_LUMA, DC_CHROMA),
            ac: pair(AC_LUMA, AC_CHROMA),
            restart_interval: 0,
        }
    }
}

impl Tables {
    /// Take over a DQT, DHT or DRI segment. Others are left alone.
    pub fn read(&mut self, segment: Segment) -> Parsed<()> {
        match segment.marker {
            marker::DQT => self.read_quantisers(segment.data),
            marker::DHT => self.read_huffman(segment.data),
            marker::DRI => {
                let interval = segment.data.first_chunk().ok_or("a DRI segment is too short")?;
                self.restart_interval = usize::from(u16::from_be_bytes(*interval));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Clause B.2.4.1.
    fn read_quantisers(&mut self, mut data: &[u8]) -> Parsed<()> {
        while let Some((&head, rest)) = data.split_first() {
            let is_wide = head >> 4 == 1;
            let size = if is_wide { 128 } else { 64 };
            let (values, rest) =
                rest.split_at_checked(size).ok_or("a quantisation table is cut off")?;
            if head >> 4 > 1 || head & 15 > 3 {
                return Err("a quantisation table has impossible parameters".into());
            }
            let table = std::array::from_fn(|i| {
                if is_wide {
                    u16::from_be_bytes([values[2 * i], values[2 * i + 1]])
                } else {
                    u16::from(values[i])
                }
            });
            self.quantisers[usize::from(head & 15)] = Some(table);
            data = rest;
        }
        Ok(())
    }

    /// Clause B.2.4.2.
    fn read_huffman(&mut self, mut data: &[u8]) -> Parsed<()> {
        while let Some((&head, rest)) = data.split_first() {
            let cut_off = "a Huffman table is cut off";
            let (counts, rest) = rest.split_first_chunk::<16>().ok_or(cut_off)?;
            let size = counts.iter().map(|&count| usize::from(count)).sum();
            let (symbols, rest) = rest.split_at_checked(size).ok_or(cut_off)?;
            let table = DecodeTable::new(HuffmanSpec { counts, symbols });
            let table = table.ok_or("a Huffman table has too many codes")?;
            let tables = match head >> 4 {
                // A difference has 15 bits at most.
                0 if !table.has_symbol(|symbol| symbol > 15) => &mut self.dc,
                1 => &mut self.ac,
                _ => return Err("a Huffman table is damaged".into()),
            };
            let place = tables.get_mut(usize::from(head & 15));
            *place.ok_or("a Huffman table has an impossible number")? = Some(table);
            data = rest;
        }
        Ok(())
    }
}

/// What the application segments say.
#[derive(Debug, Clone, Default)]
pub(super) struct Applications<'a> {
    /// JFIF: the density of the pixels across and down (T.871, clause 10.1).
    pub density: Option<[u16; 2]>,
    /// The transform byte of Adobe's segment, as T.872 has it.
    pub adobe_transform: Option<u8>,
    /// Exif: how the picture lies.
    pub orientation: Option<u8>,
    /// Numbered pieces of an ICC profile, and how many there should be.
    icc_pieces: Vec<([u8; 2], &'a [u8])>,
    /// Which field this is, from a segment that AVI files have: 1 for the one
    /// that starts at the top, and 2 for the other.
    pub field: Option<u8>,
}

impl<'a> Applications<'a> {
    pub fn read(&mut self, segment: Segment<'a>) {
        let data = segment.data;
        match segment.marker {
            marker::APP0 => {
                if let Some(&[_, _, _, x1, x0, y1, y0]) =
                    data.strip_prefix(b"JFIF\0").and_then(|rest| rest.first_chunk())
                {
                    let density = [[x1, x0], [y1, y0]].map(u16::from_be_bytes);
                    self.density = Some(density);
                } else if let Some(rest) = data.strip_prefix(b"AVI1") {
                    self.field = rest.first().copied().filter(|field| matches!(field, 1 | 2));
                }
            }
            marker::APP1 => {
                let exif = data.strip_prefix(b"Exif\0\0").and_then(orientation);
                self.orientation = self.orientation.or(exif);
            }
            marker::APP2 => {
                // ICC.1, clause B.4.
                let piece = data.strip_prefix(b"ICC_PROFILE\0");
                if let Some((&number, bytes)) = piece.and_then(|rest| rest.split_first_chunk()) {
                    self.icc_pieces.push((number, bytes));
                }
            }
            marker::APP14 => {
                if let Some(rest) = data.strip_prefix(b"Adobe") {
                    self.adobe_transform = rest.get(6).copied();
                }
            }
            _ => {}
        }
    }

    /// The ICC profile, if all of its pieces are there.
    pub fn icc_profile(&self) -> Option<Vec<u8>> {
        let mut pieces = self.icc_pieces.clone();
        pieces.sort_by_key(|(number, _)| number[0]);
        let count = pieces.first()?.0[1];
        let is_whole = pieces.len() == usize::from(count)
            && pieces.iter().zip(1u8..).all(|(&(number, _), i)| number == [i, count]);
        is_whole.then(|| pieces.iter().flat_map(|(_, bytes)| *bytes).copied().collect())
    }
}

/// The orientation tag in a TIFF header and its first directory (Exif 2.32,
/// clauses 4.5.2 and 4.6.4), if it is one of the eight.
pub(crate) fn orientation(tiff: &[u8]) -> Option<u8> {
    let is_little = match tiff.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let number = |at: usize, size: usize| {
        let bytes = tiff.get(at..at.checked_add(size)?)?;
        let join = |sum: usize, &byte: &u8| sum << 8 | usize::from(byte);
        Some(if is_little {
            bytes.iter().rev().fold(0, join)
        } else {
            bytes.iter().fold(0, join)
        })
    };
    let directory = number(4, 4)?;
    let count = number(directory, 2)?;
    let entries = (0..count).map(|i| directory + 2 + 12 * i);
    for entry in entries {
        // Tag 0x112, one value of type SHORT.
        if number(entry, 2)? == 0x112 && number(entry + 2, 2)? == 3 && number(entry + 4, 4)? == 1 {
            return u8::try_from(number(entry + 8, 2)?).ok().filter(|v| (1..=8).contains(v));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_are_found_between_other_bytes() {
        let data = [
            &[0xFF, 0xD8, 7, 0xFF, 0, 0xFF, 0xFF, 0xDD, 0, 4, 1, 2][..],
            &[0xFF, 0xD9, 0xFF, 0xE0, 0, 9, 1],
        ]
        .concat();
        let mut markers = Markers { data: &data, at: 0 };
        let segment = |marker, data| Ok(Some(Segment { marker, data }));
        assert_eq!(markers.next_segment(), segment(marker::SOI, &[]));
        assert_eq!(markers.next_segment(), segment(marker::DRI, &[1, 2]));
        assert_eq!(markers.next_segment(), segment(marker::EOI, &[]));
        assert!(markers.next_segment().is_err());
        assert_eq!(markers.next_segment(), Ok(None));
    }

    #[test]
    fn the_orientation_is_read_in_both_byte_orders() {
        let little = [
            &b"II*\0\x08\0\0\0\x02\0"[..],
            &[0x0F, 1, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            &[0x12, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0],
        ]
        .concat();
        assert_eq!(orientation(&little), Some(6));
        let big =
            [&b"MM\0*\0\0\0\x08\0\x01"[..], &[1, 0x12, 0, 3, 0, 0, 0, 1, 0, 8, 0, 0]].concat();
        assert_eq!(orientation(&big), Some(8));
        assert_eq!(orientation(&big[..19]), None);
        let mut far = little.clone();
        far[4..8].fill(0xFF);
        assert_eq!(orientation(&far), None);
        let mut ninth = big.clone();
        ninth[19] = 9;
        assert_eq!(orientation(&ninth), None);
    }

    #[test]
    fn an_icc_profile_needs_all_its_pieces() {
        let piece = |number: u8, count: u8, text: &[u8]| {
            [b"ICC_PROFILE\0", &[number, count][..], text].concat()
        };
        let (second, first) = (piece(2, 2, b"cd"), piece(1, 2, b"ab"));
        let mut applications = Applications::default();
        applications.read(Segment { marker: marker::APP2, data: &second });
        assert_eq!(applications.icc_profile(), None);
        applications.read(Segment { marker: marker::APP2, data: &first });
        assert_eq!(applications.icc_profile(), Some(b"abcd".to_vec()));
    }
}
