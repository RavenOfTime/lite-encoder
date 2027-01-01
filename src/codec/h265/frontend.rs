//! H.265 access units in, pictures in display order out.
//!
//! [`PictureDecoder`] returns pictures in decoding order. The output process
//! ([`OutputProcess`], spec C.5.2) decides when each can be shown and which
//! are never shown, holding no more pictures than the stream asks for.

use std::collections::VecDeque;
use std::time::Duration;

use crate::codec::ffv1::{AnyPicture, Form, Layout, Planar};
use crate::codec::jpeg::YuvKind;
use crate::media::{DeepFrame, Frame};
use crate::Error;

use super::annexb;
use super::decoder::{DecodedPicture, Outcome, PictureDecoder};
use super::poc::{OutputPicture, OutputProcess};

/// A 4:2:0 picture as it comes out of the decoder, with as many bits as it was
/// coded with.
#[derive(Debug, Clone)]
pub enum AnyFrame {
    Eight(Frame),
    /// 9 to 16 bits, in luma or in chroma.
    Deep(DeepFrame),
}

/// What all pictures of a stream have in common: width, height, the bit depths
/// of luma and chroma, and the planes.
type Common = (u32, u32, [u8; 2], Layout);

impl AnyFrame {
    pub fn pts(&self) -> Duration {
        match self {
            AnyFrame::Eight(frame) => frame.pts,
            AnyFrame::Deep(frame) => frame.pts,
        }
    }

    fn new(picture: AnyPicture) -> Result<AnyFrame, Error> {
        match picture {
            AnyPicture::Eight(frame) => Ok(AnyFrame::Eight(frame)),
            AnyPicture::Deep(frame) => Ok(AnyFrame::Deep(frame)),
            AnyPicture::Whole(_) => {
                Err(Error::Decode("the H.265 pictures are not 4:2:0, and only those can be taken here".into()))
            }
        }
    }

    fn eight(self) -> Result<Frame, Error> {
        match self {
            AnyFrame::Eight(frame) => Ok(frame),
            AnyFrame::Deep(frame) => Err(Error::Decode(format!(
                "the H.265 pictures are {}-bit, and only 8-bit ones can be taken here",
                frame.bit_depths[0].max(frame.bit_depths[1])
            ))),
        }
    }
}

fn format_of(picture: &AnyPicture) -> Common {
    match picture {
        AnyPicture::Eight(frame) => (frame.width, frame.height, [8, 8], Layout::YUV420),
        AnyPicture::Deep(frame) => (frame.width, frame.height, frame.bit_depths, Layout::YUV420),
        AnyPicture::Whole(picture) => (picture.width, picture.height, [picture.bits as u8; 2], picture.layout),
    }
}

/// Decodes a stream one access unit at a time.
///
/// [`Self::decode_access_unit`] and [`Self::flush`] are for 4:2:0 streams with 8
/// bits a sample and give an error for others. [`Self::decode_any_depth`] and
/// [`Self::flush_any_depth`] are for all 4:2:0 streams, [`Self::decode_any`] and
/// [`Self::flush_any`] for all streams.
///
/// [`Self::new`] decodes on the caller's thread and returns pictures as soon
/// as they are ready to be shown. [`Self::with_threads`] decodes several
/// pictures at once and returns the same pictures, only later.
#[derive(Default)]
pub struct Frontend {
    decoder: PictureDecoder,
    /// The times of the access units the decoder has not given back yet,
    /// oldest first.
    times: VecDeque<Duration>,
    output: OutputProcess<AnyPicture>,
    /// That of the stream's first picture, which every later one must have.
    format: Option<Common>,
    /// What came out of finished pictures and was not returned yet.
    ready: VecDeque<Result<AnyPicture, Error>>,
}

impl Frontend {
    /// A decoder that uses only the caller's thread. Every picture comes out
    /// of the call that completes it or a later one it has to wait for.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that works on up to `threads` pictures at once, each on a
    /// thread of its own. 1 is the same as [`Self::new`], and 0 means as many
    /// as keep every available processor busy.
    ///
    /// The pictures and errors are the same as with one thread and in the same
    /// order, but they may come out of a later call. Call [`Self::flush`] at
    /// the end *until it returns no pictures*: an error in one of the last
    /// pictures takes a call of its own.
    pub fn with_threads(threads: usize) -> Self {
        Self {
            decoder: PictureDecoder::with_threads(threads),
            ..Self::default()
        }
    }

    /// What to make of pictures that are not 4:2:0, and of RGB which YUV. As
    /// long as this is not called they come out as [`AnyPicture::Whole`], which
    /// only [`Self::decode_any`] can return. Those that are 4:2:0 always keep
    /// their bits.
    pub fn set_form(&mut self, form: Form, rgb: YuvKind) {
        self.decoder.set_form(form, rgb);
    }

    /// One access unit, Annex B, with its presentation time. Returns the
    /// pictures that can be shown now, in display order, each with the time
    /// of the packet it came from.
    ///
    /// Parameter sets can arrive in this access unit or an earlier one. A
    /// picture of another size or format than the first is an error: nothing
    /// that takes these pictures can change size in the middle of a stream.
    ///
    /// An error comes out after the pictures that were ready before it, and
    /// decoding can go on after it.
    pub fn decode_access_unit(
        &mut self,
        unit: &[u8],
        pts: Duration,
    ) -> Result<Vec<Frame>, Error> {
        eight(self.decode_any_depth(unit, pts)?)
    }

    /// [`Self::decode_access_unit`] for a 4:2:0 stream of any bit depth.
    pub fn decode_any_depth(&mut self, unit: &[u8], pts: Duration) -> Result<Vec<AnyFrame>, Error> {
        self.decode_any(unit, pts)?.into_iter().map(AnyFrame::new).collect()
    }

    /// [`Self::decode_access_unit`] for a stream of any format.
    pub fn decode_any(&mut self, unit: &[u8], pts: Duration) -> Result<Vec<AnyPicture>, Error> {
        let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
        self.times.push_back(pts);
        self.decoder.start(&nals);
        while let Some(outcome) = self.decoder.take_finished() {
            self.put_out(outcome);
        }
        self.take_ready()
    }

    /// The pictures still waiting at the end of the stream, in display order.
    ///
    /// With several threads there can be errors among the last ones: this then
    /// returns the pictures before the error, the next call the error, and so
    /// on. An empty list is the end.
    pub fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        eight(self.flush_any_depth()?)
    }

    /// [`Self::flush`] for a 4:2:0 stream of any bit depth.
    pub fn flush_any_depth(&mut self) -> Result<Vec<AnyFrame>, Error> {
        self.flush_any()?.into_iter().map(AnyFrame::new).collect()
    }

    /// [`Self::flush`] for a stream of any format.
    pub fn flush_any(&mut self) -> Result<Vec<AnyPicture>, Error> {
        while let Some(outcome) = self.decoder.wait() {
            self.put_out(outcome);
        }
        if self.ready.iter().all(Result::is_ok) {
            self.ready.extend(self.output.flush().into_iter().map(Ok));
        }
        self.take_ready()
    }

    /// Takes the next outcome in decoding order and puts what can be shown
    /// after it into `ready`.
    fn put_out(&mut self, outcome: Result<Outcome, Error>) {
        let pts = self.times.pop_front().unwrap_or_default();
        match outcome.and_then(|outcome| self.shown_after(outcome, pts)) {
            Ok(frames) => self.ready.extend(frames.into_iter().map(Ok)),
            Err(error) => self.ready.push_back(Err(error)),
        }
    }

    fn shown_after(&mut self, outcome: Outcome, pts: Duration) -> Result<Vec<AnyPicture>, Error> {
        let picture: DecodedPicture<AnyPicture> = match outcome {
            Outcome::Picture(picture) => picture.map(|frame| AnyPicture::Eight(Frame { pts, ..frame })),
            Outcome::DeepPicture(picture) => picture.map(|frame| AnyPicture::Deep(DeepFrame { pts, ..frame })),
            Outcome::PlanarPicture(picture) => picture.map(|frame| AnyPicture::Whole(Planar { pts, ..frame })),
            Outcome::NoPicture | Outcome::SkippedRasl => return Ok(Vec::new()),
        };
        let format = format_of(&picture.frame);
        let first = *self.format.get_or_insert(format);
        if format != first {
            let ((width, height, bits, _), (new_width, new_height, new_bits, _)) = (first, format);
            let change = if (width, height) != (new_width, new_height) {
                format!("size changes from {width}x{height} to {new_width}x{new_height}")
            } else if bits == new_bits {
                "chroma changes to another format".into()
            } else {
                let [bits, new_bits] = [bits, new_bits].map(|[luma, chroma]| luma.max(chroma));
                format!("bit depth changes from {bits}-bit to {new_bits}-bit")
            };
            return Err(Error::Decode(format!("the H.265 picture {change} in the middle of the stream")));
        }
        let step = OutputPicture {
            nal_unit_type: picture.nal_unit_type,
            order_count: i64::from(picture.pic_order_cnt),
            max_order_count_lsb: i64::from(picture.max_pic_order_cnt_lsb),
            no_rasl_output_flag: picture.no_rasl_output_flag,
            output: picture.pic_output_flag,
        };
        Ok(self.output.push(step, &picture.output_info, picture.frame).output)
    }

    /// Takes the pictures that are ready up to the first error, or that error
    /// if it is next.
    fn take_ready(&mut self) -> Result<Vec<AnyPicture>, Error> {
        let mut frames = Vec::new();
        while let Some(next) = self.ready.pop_front() {
            match next {
                Ok(frame) => frames.push(frame),
                Err(error) if frames.is_empty() => return Err(error),
                Err(error) => {
                    self.ready.push_front(Err(error));
                    break;
                }
            }
        }
        Ok(frames)
    }
}

/// The pictures of one call, which are all of the same format.
fn eight(frames: Vec<AnyFrame>) -> Result<Vec<Frame>, Error> {
    frames.into_iter().map(AnyFrame::eight).collect()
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
