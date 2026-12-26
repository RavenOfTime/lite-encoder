//! AV1 in MP4: the `av1C` record and the OBUs a sample may hold.
//!
//! Rules from the AV1-ISOBMFF document, sections 2.3 and 2.4. The `av1C`
//! record is also what Matroska keeps in `CodecPrivate`, so it is this
//! crate's `extra_data` for AV1 as it is.

use bytes::Bytes;

const OBU_TEMPORAL_DELIMITER: u8 = 2;

/// Whether `extra_data` is an `av1C` record: four fixed bytes, opening with
/// the marker bit and version 1, then any OBUs.
pub(crate) fn is_record(extra_data: &[u8]) -> bool {
    extra_data.len() >= 4 && extra_data[0] == 0x81
}

/// `sample` without its temporal delimiter OBUs, which MP4 samples leave out.
///
/// The usual sample has one delimiter at the front or none, and then the
/// result shares the sample's memory. A sample whose OBUs don't add up is
/// kept from the bad one on as it is: a decoder reports it better than a
/// copy can.
pub(crate) fn without_temporal_delimiters(sample: &Bytes) -> Bytes {
    let mut kept: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0;
    while pos < sample.len() {
        let (kind, end) = match read_obu(sample, pos) {
            Some(obu) => obu,
            None => (0, sample.len()),
        };
        if kind != OBU_TEMPORAL_DELIMITER {
            match kept.last_mut() {
                Some((_, last_end)) if *last_end == pos => *last_end = end,
                _ => kept.push((pos, end)),
            }
        }
        pos = end;
    }
    match kept.as_slice() {
        [] => Bytes::new(),
        [(start, end)] => sample.slice(*start..*end),
        parts => {
            let mut out = Vec::with_capacity(sample.len());
            for &(start, end) in parts {
                out.extend_from_slice(&sample[start..end]);
            }
            Bytes::from(out)
        }
    }
}

/// The OBU at `pos`: its type and where it ends. `None` when it doesn't fit.
///
/// An OBU without a size field runs to the end of the sample.
fn read_obu(sample: &[u8], pos: usize) -> Option<(u8, usize)> {
    let header = *sample.get(pos)?;
    let kind = (header >> 3) & 0x0f;
    let has_extension = header & 0x04 != 0;
    let has_size = header & 0x02 != 0;
    let mut at = pos + 1 + usize::from(has_extension);
    if !has_size {
        return Some((kind, sample.len()));
    }
    // `leb128`: 7 bits a byte, lowest first, at most 8 bytes.
    let mut size = 0u64;
    for i in 0..8 {
        let byte = *sample.get(at)?;
        at += 1;
        size |= u64::from(byte & 0x7f) << (7 * i);
        if byte & 0x80 == 0 {
            let end = at.checked_add(usize::try_from(size).ok()?)?;
            return (end <= sample.len()).then_some((kind, end));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_delimiters_are_dropped_wherever_they_are() {
        // A delimiter, a two-byte sequence header, another delimiter with an
        // extension byte, and a frame without a size field.
        let sample = Bytes::from_static(&[
            0x12, 0x00, 0x0a, 0x02, 0xaa, 0xbb, 0x16, 0x20, 0x00, 0x30, 0xcc, 0xdd,
        ]);
        assert_eq!(
            without_temporal_delimiters(&sample).as_ref(),
            [0x0a, 0x02, 0xaa, 0xbb, 0x30, 0xcc, 0xdd]
        );
        let front = sample.slice(..6);
        let out = without_temporal_delimiters(&front);
        assert_eq!(out.as_ref(), [0x0a, 0x02, 0xaa, 0xbb]);
        assert_eq!(out.as_ptr(), front[2..].as_ptr(), "shares the memory");
        let clean = sample.slice(2..6);
        assert_eq!(without_temporal_delimiters(&clean), clean);
        let only = sample.slice(..2);
        assert!(without_temporal_delimiters(&only).is_empty());
    }

    #[test]
    fn a_sample_whose_obus_do_not_add_up_is_kept_from_there_on() {
        // The second OBU claims 9 bytes and has 1.
        let sample = Bytes::from_static(&[0x12, 0x00, 0x32, 0x09, 0xaa]);
        assert_eq!(
            without_temporal_delimiters(&sample).as_ref(),
            [0x32, 0x09, 0xaa]
        );
        // A size whose bytes never end.
        let sample = Bytes::from_static(&[0x32, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
        assert_eq!(without_temporal_delimiters(&sample), sample);
    }
}
