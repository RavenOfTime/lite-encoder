//! Cutting a bare stream into pictures, each with the headers before it.

use super::header::{start, PictureHeader};
use crate::codec::mpeg2::units::units;

/// Whether the data begins like a picture with a short header.
pub fn is_short_start(data: &[u8]) -> bool {
    matches!(data, [0, 0, third, ..] if third & 0xfc == 0x80)
}

/// Says before which start codes a new access unit begins. It is told about
/// one after the other, so it works for streams that arrive piece by piece.
#[derive(Debug, Clone, Default)]
pub struct Cutter {
    has_picture: bool,
}

impl Cutter {
    pub fn is_start(&mut self, code: u8) -> bool {
        let is_picture = code == start::PICTURE;
        // The end of the sequence belongs to what is before it.
        if code == start::SEQUENCE_END {
            return false;
        }
        let is_start = self.has_picture;
        self.has_picture = is_picture;
        is_start
    }
}

/// The access units of a whole stream. The first one has what is before it.
pub fn access_units(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = vec![0];
    if is_short_start(data) {
        let mut at = 1;
        while let Some(found) = data[at..].windows(3).position(is_short_start) {
            at += found;
            // The marker of a group of blocks can look the same by chance.
            if PictureHeader::read_short(&data[at..]).is_some() {
                starts.push(at);
            }
            at += 1;
        }
    } else {
        let mut cutter = Cutter::default();
        starts.extend(units(data).filter(|unit| cutter.is_start(unit.code)).map(|unit| unit.at));
    }
    let ends = starts[1..].iter().copied().chain([data.len()]);
    starts.iter().zip(ends).map(|(&from, to)| &data[from..to]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_belong_to_the_picture_after_them() {
        let unit = |code: u8| vec![0, 0, 1, code, 0x40, 9];
        let first = [start::SEQUENCE, start::OBJECT, 0, start::FIRST_LAYER, start::USER_DATA];
        let mut first: Vec<u8> = first.into_iter().flat_map(unit).collect();
        first.extend(unit(start::PICTURE));
        let second = unit(start::PICTURE);
        let third = [unit(start::GROUP), unit(start::PICTURE), unit(start::SEQUENCE_END)].concat();
        let stream = [&first[..], &second, &third].concat();
        assert_eq!(access_units(&stream), [&first[..], &second, &third]);
        assert_eq!(access_units(&[]), [&[] as &[u8]]);
    }
}
