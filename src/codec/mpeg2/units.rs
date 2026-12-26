//! Finding the parts of a stream: headers, pictures, and what belongs together.

use super::header::{start, PictureHeader, Structure};
use super::bits::Bits;
use super::header::extension;
use crate::codec::h264::annexb::find_start_code;

/// A start code and what follows it up to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unit {
    /// The last byte of the start code, see [`start`].
    pub code: u8,
    /// Where the start code begins.
    pub at: usize,
    /// Where the data behind it begins and ends.
    pub start: usize,
    pub end: usize,
}

/// The parts of `data` in order. What comes before the first start code is
/// left out.
pub fn units(data: &[u8]) -> impl Iterator<Item = Unit> + '_ {
    let mut next = find_start_code(data, 0);
    std::iter::from_fn(move || {
        let at = next?;
        let code = *data.get(at + 3)?;
        let start = at + 4;
        next = find_start_code(data, start);
        Some(Unit { code, at, start, end: next.unwrap_or(data.len()) })
    })
}

/// Cuts a bare stream into access units: a frame each, as one picture or as two
/// fields, with the headers before it.
///
/// It is told about one unit after the other and says before which ones a new
/// access unit begins. So it works for streams that arrive piece by piece.
#[derive(Debug, Clone, Default)]
pub struct Cutter {
    /// Whether the access unit has a picture yet.
    has_picture: bool,
    /// Whether slices came after the last picture header.
    has_slices: bool,
    /// The first field of a frame, as long as the second one can follow.
    field: Option<usize>,
    /// Whether the last picture is the second field of its frame.
    is_complete: bool,
}

impl Cutter {
    /// Whether the unit with this code begins a new access unit. `data` is what
    /// follows the start code, as far as it is known: up to the next picture
    /// extension for pictures.
    pub fn is_start(&mut self, code: u8, structure: Option<Structure>) -> bool {
        match code {
            start::SEQUENCE | start::GROUP => {
                let is_start = self.has_picture && self.has_slices;
                if is_start {
                    *self = Self::default();
                }
                is_start
            }
            start::PICTURE => {
                let field = match structure {
                    Some(Structure::Field(parity)) => Some(parity),
                    _ => None,
                };
                let is_second = match (self.field, field) {
                    (Some(first), Some(second)) => first != second && !self.is_complete,
                    _ => false,
                };
                let is_start = self.has_picture && !is_second;
                self.has_picture = true;
                self.has_slices = false;
                self.is_complete = is_second;
                self.field = field;
                is_start
            }
            start::FIRST_SLICE..=start::LAST_SLICE => {
                self.has_slices = true;
                false
            }
            _ => false,
        }
    }
}

/// Which lines the picture has whose header begins at `at`, behind the start
/// code. `None` while its extension is not there.
pub fn structure_of(data: &[u8], at: usize) -> Option<Structure> {
    let mut header = PictureHeader::read(data.get(at..)?)?;
    let next = find_start_code(data, at)?;
    if *data.get(next + 3)? != start::EXTENSION {
        return Some(Structure::Frame);
    }
    let mut bits = Bits::new(&data[next + 4..]);
    if bits.read(4) == extension::PICTURE_CODING {
        header.read_extension(&mut bits);
    }
    Some(header.structure)
}

/// The access units of a whole stream. The first one has what is before it.
pub fn access_units(data: &[u8]) -> Vec<&[u8]> {
    let mut cutter = Cutter::default();
    let mut starts = vec![0];
    for unit in units(data) {
        let structure =
            if unit.code == start::PICTURE { structure_of(data, unit.start) } else { None };
        if cutter.is_start(unit.code, structure) {
            starts.push(unit.at);
        }
    }
    let ends = starts[1..].iter().copied().chain([data.len()]);
    starts.iter().zip(ends).map(|(&from, to)| &data[from..to]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(code: u8, rest: &[u8]) -> Vec<u8> {
        [&[0, 0, 1, code][..], rest].concat()
    }

    /// A picture with its extension: 3 for a frame, 1 and 2 for the fields.
    fn picture(structure: u8) -> Vec<u8> {
        let header = unit(start::PICTURE, &[0x00, 0x0f, 0xff, 0xf8]);
        [header, unit(start::EXTENSION, &[0x8f, 0xff, 0xf4 | structure, 0x00, 0x00])].concat()
    }

    fn slice(row: u8) -> Vec<u8> {
        unit(row, &[0x22, 0xf8, 0x7d, 0x29])
    }

    #[test]
    fn frames_and_pairs_of_fields_are_cut_apart() {
        let sequence = unit(start::SEQUENCE, &[0x05, 0x00, 0x40, 0x33, 0xff, 0xff, 0xe0, 0x18]);
        let group = unit(start::GROUP, &[0x00, 0x08, 0x00, 0x40]);
        let parts = [
            vec![vec![9, 9], sequence.clone(), group.clone(), picture(1), slice(1), picture(2), slice(1)],
            vec![picture(1), slice(1), slice(2), picture(2), slice(1)],
            // Two top fields do not belong together, and neither does a third
            // field to a pair.
            vec![picture(1), slice(1)],
            vec![picture(1), slice(1), picture(2), slice(1)],
            vec![picture(1), slice(1)],
            vec![picture(3), slice(1), slice(2)],
            vec![group, picture(3), slice(1)],
            vec![sequence, picture(3), slice(1), unit(start::SEQUENCE_END, &[])],
        ];
        let parts: Vec<Vec<u8>> = parts.iter().map(|part| part.concat()).collect();
        let stream = parts.concat();
        assert_eq!(access_units(&stream), parts);
        assert_eq!(units(&stream).next().unwrap().at, 2);
        assert_eq!(access_units(&[]), [&[] as &[u8]]);
    }

    #[test]
    fn an_mpeg_1_picture_has_no_extension() {
        let header = unit(start::PICTURE, &[0x00, 0x0f, 0xff, 0xf8]);
        assert_eq!(structure_of(&header, 4), None);
        let stream = [header, slice(1)].concat();
        assert_eq!(structure_of(&stream, 4), Some(Structure::Frame));
        assert_eq!(structure_of(&[picture(2), slice(1)].concat(), 4), Some(Structure::Field(1)));
    }
}
