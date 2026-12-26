//! H.265 access units in, pictures in display order out.
//!
//! [`PictureDecoder`] returns pictures in decoding order. The output process
//! ([`OutputProcess`], spec C.5.2) decides when each can be shown and which
//! are never shown, holding no more pictures than the stream asks for.

use std::time::Duration;

use crate::media::Frame;
use crate::Error;

use super::annexb;
use super::decoder::{Outcome, PictureDecoder};
use super::poc::{OutputPicture, OutputProcess};

/// Decodes a stream one access unit at a time.
#[derive(Default)]
pub struct Frontend {
    decoder: PictureDecoder,
    output: OutputProcess<Frame>,
    /// Size of the stream's first picture, which every later one must have.
    size: Option<(u32, u32)>,
}

impl Frontend {
    pub fn new() -> Self {
        Self::default()
    }

    /// One access unit, Annex B, with its presentation time. Returns the
    /// pictures that can be shown now, in display order, each with the time
    /// of the packet it came from.
    ///
    /// Parameter sets can arrive in this access unit or an earlier one. A
    /// picture of another size than the first is an error: nothing that
    /// takes these pictures can change size in the middle of a stream.
    pub fn decode_access_unit(
        &mut self,
        unit: &[u8],
        pts: Duration,
    ) -> Result<Vec<Frame>, Error> {
        let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
        let picture = match self.decoder.decode(&nals)? {
            Outcome::Picture(picture) => picture,
            Outcome::NoPicture | Outcome::SkippedRasl => return Ok(Vec::new()),
        };
        let mut frame = picture.frame;
        frame.pts = pts;
        let size = (frame.width, frame.height);
        let first = *self.size.get_or_insert(size);
        if size != first {
            return Err(Error::Decode(format!(
                "the H.265 picture size changes from {}x{} to {}x{} in the middle of the stream",
                first.0, first.1, size.0, size.1
            )));
        }
        let step = OutputPicture {
            nal_unit_type: picture.nal_unit_type,
            order_count: i64::from(picture.pic_order_cnt),
            max_order_count_lsb: i64::from(picture.max_pic_order_cnt_lsb),
            no_rasl_output_flag: picture.no_rasl_output_flag,
            output: picture.pic_output_flag,
        };
        Ok(self.output.push(step, &picture.output_info, frame).output)
    }

    /// The pictures still waiting at the end of the stream, in display
    /// order.
    pub fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        Ok(self.output.flush())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::nal::NalHeader;

    macro_rules! fixture {
        ($name:literal) => {
            (
                $name,
                include_bytes!(concat!("../../../tests/fixtures/", $name)).as_slice(),
            )
        };
    }

    /// Every H.265 Annex B fixture the decoder can decode.
    const FIXTURES: &[(&str, &[u8])] = &[
        fixture!("x265-hevc-352x288.hevc"),
        fixture!("x265-hevc-cra-rasl-176x144.hevc"),
        fixture!("x265-hevc-intra-174x142.hevc"),
        fixture!("x265-hevc-intra-scaling-slices-176x144.hevc"),
        fixture!("x265-hevc-lossless-64x64.hevc"),
        fixture!("x265-hevc-pb-176x144.hevc"),
        fixture!("x265-hevc-pb-crop-170x138.hevc"),
        fixture!("x265-hevc-weighted-176x144.hevc"),
        fixture!("kvazaar-hevc-intra-tiles-176x144.hevc"),
        fixture!("kvazaar-hevc-pb-amp-176x144.hevc"),
    ];

    fn stream(name: &str) -> &'static [u8] {
        FIXTURES
            .iter()
            .find(|(fixture, _)| *fixture == name)
            .expect("known fixture")
            .1
    }

    /// The time given to access unit `index`: unlike any display position,
    /// so a frame's time says which packet it came from.
    fn time(index: usize) -> Duration {
        Duration::from_millis(1000 + 7 * index as u64)
    }

    /// The units whose pictures `annexb::placements` marks as output, in
    /// display order.
    fn placed(units: &[Vec<u8>]) -> Vec<Duration> {
        let refs: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
        let placements = annexb::placements(&refs).unwrap();
        let mut order: Vec<usize> =
            (0..units.len()).filter(|&index| placements[index].output).collect();
        order.sort_by_key(|&index| placements[index].position);
        order.into_iter().map(time).collect()
    }

    /// The times of the pictures the front end puts out, in order.
    fn shown(units: &[Vec<u8>]) -> Vec<Duration> {
        let mut frontend = Frontend::new();
        let mut out = Vec::new();
        for (index, unit) in units.iter().enumerate() {
            out.extend(frontend.decode_access_unit(unit, time(index)).unwrap());
        }
        out.extend(frontend.flush().unwrap());
        assert_eq!(frontend.output.held(), 0);
        out.into_iter().map(|frame| frame.pts).collect()
    }

    #[test]
    fn output_is_what_placements_marks_in_the_same_order() {
        for (name, stream) in FIXTURES {
            let units = annexb::access_units(stream);
            let shown = shown(&units);
            assert!(!shown.is_empty(), "{name}");
            assert_eq!(shown, placed(&units), "{name}");
        }
    }

    #[test]
    fn no_more_pictures_are_held_than_the_stream_allows() {
        let mut most_waiting = 0;
        for (name, stream) in FIXTURES {
            let mut decoder = PictureDecoder::new();
            let mut frontend = Frontend::new();
            for (index, unit) in annexb::access_units(stream).iter().enumerate() {
                let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
                let outcome = decoder.decode(&nals).unwrap();
                frontend.decode_access_unit(unit, time(index)).unwrap();
                let Outcome::Picture(picture) = outcome else {
                    continue;
                };
                let info = picture.output_info;
                let (held, waiting) = (frontend.output.held(), frontend.output.waiting());
                assert!(
                    held <= info.max_dec_pic_buffering as usize,
                    "{name}: {held} pictures held after unit {index}"
                );
                assert!(
                    waiting <= info.max_num_reorder_pics as usize,
                    "{name}: {waiting} pictures waiting after unit {index}"
                );
                most_waiting = most_waiting.max(waiting);
            }
        }
        assert!(most_waiting >= 2, "no fixture makes pictures wait");
    }

    /// The first unit of `stream` with the given NAL unit type.
    fn unit_with(units: &[Vec<u8>], kind: u8) -> usize {
        units
            .iter()
            .position(|unit| {
                annexb::nal_units(unit)
                    .any(|nal| NalHeader::parse(nal).is_some_and(|h| h.nal_unit_type == kind))
            })
            .expect("unit present")
    }

    #[test]
    fn a_cra_after_an_end_of_sequence_drops_the_waiting_pictures() {
        // The end of sequence gives the CRA NoRaslOutputFlag 1: its RASL
        // pictures are not decoded and the pictures waiting for output are
        // dropped (spec C.5.2.2).
        let mut units = annexb::access_units(stream("x265-hevc-352x288.hevc"));
        assert_eq!(shown(&units).len(), 25);
        let cra = unit_with(&units, 21);
        units[cra - 1].extend_from_slice(&[0, 0, 0, 1, 36 << 1, 1]);
        let shown = shown(&units);
        assert_eq!(shown.len(), 21);
        assert_eq!(shown, placed(&units));
    }

    /// Set `no_output_of_prior_pics_flag` in the IDR slices of a unit. It is
    /// the second bit of the slice header, after the two-byte NAL header.
    fn set_no_output_of_prior_pics(unit: &mut [u8]) {
        for at in 0..unit.len() - 6 {
            if unit[at..at + 3] == [0, 0, 1] && matches!((unit[at + 3] >> 1) & 0x3f, 19 | 20) {
                unit[at + 5] |= 0x40;
            }
        }
    }

    #[test]
    fn an_idr_drops_the_waiting_pictures_only_when_it_says_so() {
        // Units up to a point where pictures wait, then the stream again
        // from its IDR.
        let whole = annexb::access_units(stream("x265-hevc-pb-176x144.hevc"));
        let mut units = whole[..7].to_vec();
        units.extend_from_slice(&whole);
        assert_eq!(shown(&units).len(), 7 + whole.len());
        assert_eq!(shown(&units), placed(&units));

        set_no_output_of_prior_pics(&mut units[7]);
        let kept = shown(&units);
        assert!(kept.len() < 7 + whole.len(), "no picture was dropped");
        assert_eq!(kept, placed(&units));
    }

    #[test]
    fn a_change_of_picture_size_is_an_error_naming_both_sizes() {
        let mut units = annexb::access_units(stream("x265-hevc-pb-176x144.hevc"));
        units.extend(annexb::access_units(stream("x265-hevc-pb-crop-170x138.hevc")));
        let mut frontend = Frontend::new();
        let error = units
            .iter()
            .find_map(|unit| frontend.decode_access_unit(unit, Duration::ZERO).err())
            .expect("the size change is refused");
        let message = error.to_string();
        assert!(
            message.contains("from 176x144 to 170x138"),
            "message: {message}"
        );
    }
}
