//! Decoded pictures waiting for their turn in display order.
//!
//! A decoder emits pictures in decode order, which with B-frames is not the
//! order they are displayed in. The queue holds each picture until nothing
//! that could come before it is still missing, then releases it.

use h264_reader::nal::sps::{PicOrderCntType, SeqParameterSet};

use crate::media::Frame;
use crate::Error;

use super::poc::Poc;
use super::slice::frame_height_mbs;

/// How long pictures wait for their turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputDelay {
    /// The most pictures that may be held back.
    pub depth: usize,
    /// Also release a picture at once when no other picture can come before it.
    pub release_next: bool,
}

/// The output delay a stream declares, from its SPS (spec E.2.1).
///
/// A stream with one reference frame and no declared reordering needs care.
/// Most have no B pictures: their counts run 0, 1, 2, 3 and each picture
/// should come out at once. But some conformance streams have one reference
/// frame and B pictures too, with counts 0, 3, 1, 2, 6, 4, 5, so one picture
/// has to wait. Holding one picture and releasing it early when nothing can
/// come before it covers both.
///
/// The Baseline profile gets no special treatment. It has no B pictures, but
/// its P pictures can still be shown in another order than they are coded.
pub fn output_delay(sps: &SeqParameterSet) -> OutputDelay {
    if let Some(restrictions) = sps
        .vui_parameters
        .as_ref()
        .and_then(|vui| vui.bitstream_restrictions.as_ref())
    {
        return OutputDelay {
            depth: restrictions.max_num_reorder_frames as usize,
            release_next: false,
        };
    }
    if matches!(sps.pic_order_cnt, PicOrderCntType::TypeTwo) {
        return OutputDelay {
            depth: 0,
            release_next: false,
        };
    }
    if sps.max_num_ref_frames <= 1 {
        return OutputDelay {
            depth: 1,
            release_next: true,
        };
    }
    let Some(max_dpb_mbs) = max_dpb_mbs(sps.level_idc) else {
        return OutputDelay {
            depth: 16,
            release_next: false,
        };
    };
    let mbs = u64::from(sps.pic_width_in_mbs()) * u64::from(frame_height_mbs(sps));
    let depth = max_dpb_mbs
        .checked_div(mbs)
        .map_or(16, |depth| depth.min(16) as usize);
    OutputDelay {
        depth,
        release_next: false,
    }
}

/// Table A-1's `MaxDpbMbs` for a `level_idc`, or `None` for an unknown level.
fn max_dpb_mbs(level_idc: u8) -> Option<u64> {
    Some(match level_idc {
        9 | 10 => 396,
        11 => 900,
        12 | 13 | 20 => 2376,
        21 => 4752,
        22 | 30 => 8100,
        31 => 18000,
        32 => 20480,
        40 | 41 => 32768,
        42 => 34816,
        50 => 110400,
        51 | 52 => 184320,
        60..=62 => 696320,
        _ => return None,
    })
}

#[derive(Debug)]
struct Held<T> {
    frame: T,
    poc: Poc,
}

/// Decoded pictures waiting for their turn to be shown. `T` is a picture with
/// whatever goes with it.
#[derive(Debug)]
pub struct OutputQueue<T = Frame> {
    held: Vec<Held<T>>,
    /// POC of the last picture released in the current sequence.
    last_released: Option<i64>,
}

impl<T> Default for OutputQueue<T> {
    fn default() -> Self {
        Self {
            held: Vec::new(),
            last_released: None,
        }
    }
}

impl<T> OutputQueue<T> {
    /// Adds a picture and returns the ones that are now ready, in display order.
    pub fn push(&mut self, frame: T, poc: Poc, delay: OutputDelay) -> Result<Vec<T>, Error> {
        let mut out = Vec::new();
        if poc.starts_sequence {
            self.release_all(&mut out);
            self.last_released = None;
        }
        self.held.push(Held { frame, poc });

        while self.held.len() > delay.depth {
            self.release_lowest(&mut out)?;
        }
        if delay.release_next {
            while let Some(held) = self.lowest() {
                let ready = held.poc.starts_sequence
                    || self
                        .last_released
                        .is_some_and(|last| held.poc.output <= last + 1);
                if !ready {
                    break;
                }
                self.release_lowest(&mut out)?;
            }
        }
        Ok(out)
    }

    /// Returns everything still waiting, in display order.
    pub fn flush(&mut self) -> Vec<T> {
        let mut out = Vec::new();
        self.release_all(&mut out);
        out
    }

    fn lowest_index(&self) -> Option<usize> {
        self.held
            .iter()
            .enumerate()
            .min_by_key(|(_, held)| held.poc.output)
            .map(|(index, _)| index)
    }

    fn lowest(&self) -> Option<&Held<T>> {
        self.lowest_index().map(|index| &self.held[index])
    }

    fn release_lowest(&mut self, out: &mut Vec<T>) -> Result<(), Error> {
        let Some(index) = self.lowest_index() else {
            return Ok(());
        };
        // Removed before the check, so a picture that is too late to show
        // cannot block the ones after it.
        let held = self.held.remove(index);
        let output = held.poc.output;
        if self.last_released.is_some_and(|last| output < last) {
            return Err(Error::Decode(
                "stream needs more reordering than it declares".into(),
            ));
        }
        self.last_released = Some(output);
        out.push(held.frame);
        Ok(())
    }

    fn release_all(&mut self, out: &mut Vec<T>) {
        while let Some(index) = self.lowest_index() {
            let held = self.held.remove(index);
            out.push(held.frame);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use h264_reader::nal::Nal;
    use h264_reader::nal::sps::{
        BitstreamRestrictions, FrameMbsFlags, PicOrderCntType, SeqParameterSet, VuiParameters,
    };
    use std::time::Duration;

    fn frame(index: usize) -> Frame {
        Frame {
            pts: Duration::from_millis(index as u64 * 40),
            width: 1,
            height: 1,
            planes: [vec![], vec![], vec![]],
            strides: [0, 0, 0],
            concealed_macroblocks: 0,
        }
    }

    fn poc(output: i64, starts_sequence: bool) -> Poc {
        Poc {
            decoding: output,
            output,
            decoding_fields: [output; 2],
            output_fields: [output; 2],
            starts_sequence,
        }
    }

    fn queue_pocs(
        outputs: &[i64],
        delay: OutputDelay,
        starts: &[bool],
    ) -> (Vec<i64>, OutputQueue) {
        let mut queue = OutputQueue::default();
        let mut got = Vec::new();
        for (index, &output) in outputs.iter().enumerate() {
            let starts = starts.get(index).copied().unwrap_or(false) || index == 0;
            for frame in queue
                .push(frame(index), poc(output, starts), delay)
                .unwrap()
            {
                got.push(frame.pts.as_millis() as i64 / 40);
            }
        }
        (got, queue)
    }

    #[test]
    fn depth_zero_passes_pictures_straight_through() {
        let delay = OutputDelay {
            depth: 0,
            release_next: false,
        };
        let (got, mut queue) = queue_pocs(&[0, 1, 2, 3], delay, &[false; 4]);
        assert_eq!(got, [0, 1, 2, 3]);
        assert!(queue.flush().is_empty());
    }

    #[test]
    fn depth_two_releases_in_poc_order() {
        let delay = OutputDelay {
            depth: 2,
            release_next: false,
        };
        let (mut got, mut queue) =
            queue_pocs(&[0, 8, 4, 2, 6, 16, 12, 10, 14], delay, &[false; 9]);
        for frame in queue.flush() {
            got.push(frame.pts.as_millis() as i64 / 40);
        }
        assert_eq!(
            got.iter().map(|&i| [0, 8, 4, 2, 6, 16, 12, 10, 14][i as usize]).collect::<Vec<_>>(),
            [0, 2, 4, 6, 8, 10, 12, 14, 16]
        );
    }

    #[test]
    fn release_next_passes_one_reference_stream_through() {
        let delay = OutputDelay {
            depth: 1,
            release_next: true,
        };
        let (got, mut queue) = queue_pocs(&[0, 1, 2, 3], delay, &[false; 4]);
        assert_eq!(got, [0, 1, 2, 3]);
        assert!(queue.flush().is_empty());
    }

    #[test]
    fn release_next_sorts_three_reference_stream_with_b_pictures() {
        let delay = OutputDelay {
            depth: 1,
            release_next: true,
        };
        let (mut got, mut queue) = queue_pocs(&[0, 3, 1, 2, 6, 4, 5], delay, &[false; 7]);
        for frame in queue.flush() {
            got.push(frame.pts.as_millis() as i64 / 40);
        }
        assert_eq!(
            got.iter().map(|&i| [0, 3, 1, 2, 6, 4, 5][i as usize]).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn a_new_sequence_releases_everything_first() {
        let delay = OutputDelay {
            depth: 4,
            release_next: false,
        };
        let mut queue = OutputQueue::default();
        let mut got = Vec::new();
        for (index, output) in [10i64, 12, 11].into_iter().enumerate() {
            for frame in queue.push(frame(index), poc(output, index == 0), delay).unwrap() {
                got.push(frame.pts.as_millis() as i64 / 40);
            }
        }
        for frame in queue.push(frame(3), poc(0, true), delay).unwrap() {
            got.push(frame.pts.as_millis() as i64 / 40);
        }
        assert_eq!(got, [0, 2, 1]);
        for frame in queue.flush() {
            got.push(frame.pts.as_millis() as i64 / 40);
        }
        assert_eq!(got, [0, 2, 1, 3]);
    }

    #[test]
    fn equal_pocs_keep_arrival_order() {
        let delay = OutputDelay {
            depth: 1,
            release_next: false,
        };
        let (got, mut queue) = queue_pocs(&[5, 5, 5], delay, &[false; 3]);
        assert_eq!(got, [0, 1]);
        let tail = queue.flush();
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].pts, Duration::from_millis(2 * 40));
    }

    #[test]
    fn a_poc_below_the_last_released_is_an_error() {
        let delay = OutputDelay {
            depth: 1,
            release_next: false,
        };
        let mut queue = OutputQueue::default();
        queue.push(frame(0), poc(0, true), delay).unwrap();
        queue.push(frame(1), poc(6, false), delay).unwrap();
        queue.push(frame(2), poc(2, false), delay).unwrap();
        queue.push(frame(3), poc(4, false), delay).unwrap();
        let err = queue.push(frame(4), poc(1, false), delay).unwrap_err();
        assert!(err
            .to_string()
            .contains("needs more reordering than it declares"));

        // Only the late picture is lost; the next one comes out as usual.
        let next = queue.push(frame(5), poc(8, false), delay).unwrap();
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].pts, Duration::from_millis(40));
    }

    fn fixture_sps() -> SeqParameterSet {
        let fixture = include_bytes!("../../../tests/fixtures/tapo-1080p-cabac-8x8.h264");
        let sps_bytes = crate::codec::h264::annexb::nal_units(fixture)
            .find(|nal| nal.first().is_some_and(|header| header & 0x1f == 7))
            .expect("fixture SPS");
        let sps_nal = h264_reader::nal::RefNal::new(sps_bytes, &[], true);
        SeqParameterSet::from_bits(sps_nal.rbsp_bits()).expect("fixture SPS")
    }

    #[test]
    fn bitstream_restrictions_set_the_reorder_depth() {
        let mut sps: SeqParameterSet = fixture_sps();
        sps.profile_idc = h264_reader::nal::sps::ProfileIdc::from(100);
        sps.max_num_ref_frames = 4;
        sps.vui_parameters = Some(VuiParameters {
            bitstream_restrictions: Some(BitstreamRestrictions {
                max_num_reorder_frames: 3,
                ..Default::default()
            }),
            ..Default::default()
        });
        assert_eq!(
            output_delay(&sps),
            OutputDelay {
                depth: 3,
                release_next: false,
            }
        );
    }

    #[test]
    fn baseline_waits_like_any_other_profile() {
        let mut sps: SeqParameterSet = fixture_sps();
        sps.vui_parameters = None;
        sps.pic_order_cnt = PicOrderCntType::TypeZero {
            log2_max_pic_order_cnt_lsb_minus4: 4,
        };
        for max_refs in [1, 4] {
            sps.max_num_ref_frames = max_refs;
            let [baseline, high] = [66, 100].map(|profile| {
                sps.profile_idc = h264_reader::nal::sps::ProfileIdc::from(profile);
                output_delay(&sps)
            });
            assert_eq!(baseline, high, "{max_refs} reference frames");
            assert!(baseline.depth > 0, "{max_refs} reference frames");
        }
    }

    #[test]
    fn type_two_uses_no_reordering() {
        let mut sps: SeqParameterSet = fixture_sps();
        sps.vui_parameters = None;
        sps.pic_order_cnt = PicOrderCntType::TypeTwo;
        assert_eq!(
            output_delay(&sps),
            OutputDelay {
                depth: 0,
                release_next: false,
            }
        );
    }

    #[test]
    fn one_reference_frame_releases_next() {
        let mut sps: SeqParameterSet = fixture_sps();
        sps.vui_parameters = None;
        sps.profile_idc = h264_reader::nal::sps::ProfileIdc::from(100);
        sps.pic_order_cnt = PicOrderCntType::TypeZero {
            log2_max_pic_order_cnt_lsb_minus4: 4,
        };
        for max_refs in [0, 1] {
            sps.max_num_ref_frames = max_refs;
            assert_eq!(
                output_delay(&sps),
                OutputDelay {
                    depth: 1,
                    release_next: true,
                }
            );
        }
        sps.max_num_ref_frames = 2;
        let mbs = u64::from(sps.pic_width_in_mbs()) * u64::from(sps.pic_height_in_map_units());
        assert_eq!(
            output_delay(&sps).depth,
            (max_dpb_mbs(sps.level_idc).unwrap() / mbs).min(16) as usize
        );
    }

    #[test]
    fn level_limits_the_depth_and_caps_at_sixteen() {
        let mut sps: SeqParameterSet = fixture_sps();
        sps.vui_parameters = None;
        sps.profile_idc = h264_reader::nal::sps::ProfileIdc::from(100);
        sps.pic_order_cnt = PicOrderCntType::TypeZero {
            log2_max_pic_order_cnt_lsb_minus4: 4,
        };
        sps.max_num_ref_frames = 4;
        sps.pic_width_in_mbs_minus1 = 3;
        sps.pic_height_in_map_units_minus1 = 3;
        sps.frame_mbs_flags = FrameMbsFlags::Frames;
        sps.level_idc = 10;
        assert_eq!(
            output_delay(&sps),
            OutputDelay {
                depth: 16,
                release_next: false,
            }
        );

        sps.level_idc = 21;
        assert_eq!(
            output_delay(&sps),
            OutputDelay {
                depth: 16,
                release_next: false,
            }
        );

        sps.pic_width_in_mbs_minus1 = 15;
        sps.pic_height_in_map_units_minus1 = 15;
        sps.level_idc = 21;
        assert_eq!(
            output_delay(&sps),
            OutputDelay {
                depth: 16,
                release_next: false,
            }
        );

        sps.level_idc = 10;
        // 396 / 256 = 1.
        assert_eq!(
            output_delay(&sps),
            OutputDelay {
                depth: 1,
                release_next: false,
            }
        );

        sps.level_idc = 99;
        assert_eq!(
            output_delay(&sps),
            OutputDelay {
                depth: 16,
                release_next: false,
            }
        );
    }
}
