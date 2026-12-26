//! What a container says about AV1, taken from the stream where the file
//! doesn't say it.

use crate::codec::av1_decode::bits::BitReader;
use crate::codec::av1_decode::sequence::SequenceHeader;
use crate::codec::av1_decode::stream::{next_obu, OBU_SEQUENCE_HEADER};

const OBU_FRAME_HEADER: u32 = 3;
const OBU_FRAME: u32 = 6;

/// The first sequence header of a temporal unit, and the `av1C` record it
/// makes (AV1-ISOBMFF, 2.3.3), which is this crate's `extra_data`.
pub(crate) fn setup(mut unit: &[u8]) -> Option<(SequenceHeader, Vec<u8>)> {
    while !unit.is_empty() {
        let obu = next_obu(&mut unit).ok()?;
        if obu.obu_type != OBU_SEQUENCE_HEADER {
            continue;
        }
        let sequence = SequenceHeader::parse(obu.payload).ok()?;
        let point = sequence.operating_points.first().copied().unwrap_or_default();
        let flags = [
            point.seq_tier,
            sequence.bit_depth > 8,
            sequence.bit_depth > 10,
            sequence.mono_chrome,
            sequence.subsampling_x,
            sequence.subsampling_y,
        ];
        let flags = flags.iter().fold(0, |all, &flag| all << 1 | u8::from(flag));
        let mut record = vec![
            0x81,
            (sequence.profile << 5 | point.seq_level_idx) as u8,
            flags << 2 | sequence.chroma_sample_position as u8,
            0,
        ];
        // The same OBU, with its size said and no layer.
        record.push((OBU_SEQUENCE_HEADER << 3) as u8 | 2);
        let mut size = obu.payload.len();
        while size >= 0x80 {
            record.push(size as u8 | 0x80);
            size >>= 7;
        }
        record.push(size as u8);
        record.extend_from_slice(obu.payload);
        return Some((sequence, record));
    }
    None
}

/// Whether decoding can start at a temporal unit: it has a sequence header,
/// and its first frame is a key frame that is shown.
pub(crate) fn is_key(mut unit: &[u8]) -> bool {
    let mut sequence = None;
    while !unit.is_empty() {
        let Ok(obu) = next_obu(&mut unit) else {
            return false;
        };
        match obu.obu_type {
            OBU_SEQUENCE_HEADER => sequence = SequenceHeader::parse(obu.payload).ok(),
            OBU_FRAME_HEADER | OBU_FRAME => {
                // 5.9.2: `show_existing_frame`, `frame_type` and `show_frame`.
                return sequence.is_some_and(|sequence| {
                    sequence.reduced_still_picture_header
                        || BitReader::new(obu.payload).f(4).is_ok_and(|bits| bits == 0b0001)
                });
            }
            _ => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::{Demuxer, Mp4Demuxer};

    #[test]
    fn the_record_says_what_that_of_an_mp4_does() {
        let mp4 = include_bytes!("../../tests/fixtures/mp4-av1-opus.mp4");
        let mut demuxer = Mp4Demuxer::new(mp4).unwrap();
        let track = demuxer.tracks()[0].clone();
        let mut keys = 0;
        while let Some(packet) = demuxer.read_packet().unwrap() {
            if packet.track != track.id {
                continue;
            }
            assert_eq!(is_key(&packet.data), packet.keyframe, "{:?}", packet.pts);
            if packet.keyframe {
                let (sequence, record) = setup(&packet.data).unwrap();
                // This file's own copy of the header is not quite the stream's.
                assert_eq!(record[..13], track.extra_data[..13]);
                assert!(packet.data.starts_with(&record[4..]));
                let (again, same) = setup(&record[4..]).unwrap();
                assert!(again == sequence && same == record);
                keys += 1;
            }
        }
        assert!(keys > 0);
        assert!(setup(&[]).is_none() && !is_key(&[]) && !is_key(&[0x32, 5, 1]));
    }
}
