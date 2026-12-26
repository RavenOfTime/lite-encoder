//! H.264 streams cut out of a longer one, which start with an I picture that is
//! not an IDR picture. Recordings of broadcasts and copied parts of files do.

use std::time::Duration;

use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::media::{Decoder, Frame};

/// 48 pictures. Every 16th is an I picture, and only the first of them is an
/// IDR picture. B pictures shown before the others refer to them, and some are
/// references themselves.
const OPEN_GOP: &[u8] = include_bytes!("fixtures/x264-open-gop-160x96.h264");

fn decode(units: &[&[u8]], threads: usize) -> Vec<Frame> {
    let mut decoder = Frontend::with_threads(threads);
    let mut frames = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        let time = Duration::from_millis(i as u64);
        frames.extend(decoder.decode_access_unit(unit, time).unwrap());
    }
    loop {
        let last = decoder.flush().unwrap();
        if last.is_empty() {
            return frames;
        }
        frames.extend(last);
    }
}

#[test]
fn decoding_starts_at_any_i_picture() {
    let units = annexb::access_units(OPEN_GOP);
    let units: Vec<&[u8]> = units.iter().map(|unit| &unit[..]).collect();
    let has = |unit: &[u8], kind: u8| annexb::nal_units(unit).any(|nal| nal[0] & 0x1f == kind);
    let starts: Vec<usize> = (0..units.len()).filter(|&i| has(units[i], 7)).collect();
    assert_eq!(starts.len(), 3);
    assert_eq!(units.iter().filter(|unit| has(unit, 5)).count(), 1);

    let all = decode(&units, 1);
    assert_eq!(all.len(), 48);
    for (nth, &start) in starts.iter().enumerate() {
        for threads in [1, 4] {
            let part = decode(&units[start..], threads);
            // The pictures shown before the I picture are left out, the others
            // are exactly those of the whole stream.
            let expected = &all[16 * nth..];
            assert_eq!(part.len(), expected.len(), "from {start}, {threads} threads");
            for (i, (part, whole)) in part.iter().zip(expected).enumerate() {
                assert!(part.planes == whole.planes, "picture {i} from {start}");
                assert_eq!(part.pts + Duration::from_millis(start as u64), whole.pts);
            }
        }
    }
}

#[test]
fn a_picture_that_needs_missing_ones_is_still_an_error() {
    let units = annexb::access_units(OPEN_GOP);
    // Not an I picture.
    let result = Frontend::new().decode_access_unit(units[1], Duration::ZERO);
    assert!(result.is_err());
}
