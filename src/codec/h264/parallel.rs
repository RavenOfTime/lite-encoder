//! GOP-parallel H.264 decode.
//!
//! An IDR picture starts an independent coded video sequence: nothing after
//! it refers to anything before it, `frame_num` restarts at zero and the
//! decoded picture buffer is emptied. That makes every access unit from one
//! IDR through the access unit before the next IDR a self-contained GOP, so
//! a fresh [`Frontend`] per GOP reproduces the sequential decoder's output
//! for that GOP bit for bit.
//!
//! A fresh front end starts without parameter sets. When a GOP's IDR access
//! unit does not repeat SPS/PPS, the decoder prepends the latest sets
//! carried earlier in the stream, so a parameter-set change between GOPs is
//! respected.
//!
//! The decoder has no picture reordering (no B slices, no output bumping):
//! every access unit yields its picture immediately in decoding order. That
//! is what makes concatenating the GOP results in stream order the complete
//! output, with timestamps assigned by each access unit's global index.

use std::time::Duration;

use crate::media::Frame;
use crate::Error;

use super::annexb;
use super::decoder::Frontend;

/// One GOP's slice of the access-unit index list, inclusive start and
/// exclusive end. Access units are contiguous within a GOP.
#[derive(Debug, Clone, Copy)]
struct Gop<'a> {
    start: usize,
    end: usize,
    /// SPS and PPS in effect from earlier in the stream at this GOP's first
    /// access unit.
    parameter_sets: ParameterSets<'a>,
}

/// The most recent SPS and PPS seen in stream order.
///
/// A fresh front end per GOP has no parameter sets of its own. When a GOP's
/// IDR access unit does not repeat them, it inherits what earlier access
/// units carried, not necessarily the stream's first copies: a stream may
/// change its parameter sets between GOPs.
#[derive(Debug, Clone, Copy, Default)]
struct ParameterSets<'a> {
    sps: Option<&'a [u8]>,
    pps: Option<&'a [u8]>,
}

impl<'a> ParameterSets<'a> {
    /// Records any SPS or PPS NAL that `access_unit` carries.
    fn observe(&mut self, access_unit: &'a [u8]) {
        for nal in annexb::nal_units(access_unit) {
            match nal.first().map(|header| header & 0x1f) {
                Some(7) => self.sps = Some(nal),
                Some(8) => self.pps = Some(nal),
                _ => {}
            }
        }
    }

    /// `access_unit` with whichever of its parameter sets are missing
    /// prepended in Annex B form.
    ///
    /// Returns `None` when the unit already carries both, or when nothing
    /// earlier in the stream supplies what it lacks.
    fn prefix(&self, access_unit: &[u8]) -> Option<Vec<u8>> {
        let mut has_sps = false;
        let mut has_pps = false;
        for nal in annexb::nal_units(access_unit) {
            match nal.first().map(|header| header & 0x1f) {
                Some(7) => has_sps = true,
                Some(8) => has_pps = true,
                _ => {}
            }
        }
        let sps = if has_sps { None } else { self.sps };
        let pps = if has_pps { None } else { self.pps };
        if sps.is_none() && pps.is_none() {
            return None;
        }
        let extra = sps.map_or(0, |nal| 4 + nal.len()) + pps.map_or(0, |nal| 4 + nal.len());
        let mut prefixed = Vec::with_capacity(extra + access_unit.len());
        for nal in [sps, pps].into_iter().flatten() {
            prefixed.extend_from_slice(&[0, 0, 0, 1]);
            prefixed.extend_from_slice(nal);
        }
        prefixed.extend_from_slice(access_unit);
        Some(prefixed)
    }
}

/// Decodes an Annex B stream using up to `threads` workers.
///
/// `threads == 0` means one worker per available CPU. A stream with fewer
/// than two GOPs (all the checked-in fixtures have a single IDR) runs the
/// sequential path, which is also the exact output the parallel path must
/// reproduce.
///
/// Timestamps are synthesized from the SPS VUI frame rate when present,
/// otherwise 25 fps, using the same formula as the Annex B demuxer.
pub fn decode_parallel(data: &[u8], threads: usize) -> Result<Vec<Frame>, Error> {
    let fps = u64::from(annexb::sps_frame_rate(data).unwrap_or(25));
    decode_parallel_with_pts(data, threads, |index| {
        Duration::from_millis(index as u64 * 1000 / fps)
    })
}

/// As [`decode_parallel`], with caller-supplied timestamps by access-unit
/// index.
pub fn decode_parallel_with_pts<F>(
    data: &[u8],
    threads: usize,
    pts_for: F,
) -> Result<Vec<Frame>, Error>
where
    F: Fn(usize) -> Duration + Sync,
{
    let threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    let access_units = annexb::access_units(data);
    let gops = split_gops(&access_units);

    if threads <= 1 || gops.len() <= 1 {
        return decode_range(&access_units, &gops, &pts_for);
    }

    let workers = threads.min(gops.len());
    let per_worker = gops.len().div_ceil(workers);
    let chunks: Vec<&[Gop<'_>]> = gops.chunks(per_worker).collect();
    let results: Vec<Result<Vec<Frame>, Error>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                let access_units = &access_units;
                let pts_for = &pts_for;
                scope.spawn(move || decode_range(access_units, chunk, pts_for))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("decode worker panicked"))
            .collect()
    });

    let mut frames = Vec::new();
    for result in results {
        frames.extend(result?);
    }
    Ok(frames)
}

/// Splits access units at IDR access units and records the parameter sets
/// each GOP inherits from earlier in the stream.
///
/// A stream without an IDR is one group and takes the sequential fallback.
fn split_gops<'a>(access_units: &[&'a [u8]]) -> Vec<Gop<'a>> {
    let mut gops: Vec<Gop<'a>> = Vec::new();
    let mut parameter_sets = ParameterSets::default();
    for (index, au) in access_units.iter().enumerate() {
        let au = *au;
        let is_idr = annexb::nal_units(au)
            .any(|nal| nal.first().is_some_and(|header| header & 0x1f == 5));
        if is_idr || gops.is_empty() {
            gops.push(Gop {
                start: index,
                end: index + 1,
                parameter_sets,
            });
        } else if let Some(last) = gops.last_mut() {
            last.end = index + 1;
        }
        // Parameter sets carried by this unit are part of the unit itself,
        // so they are only in the prefix for later GOPs.
        parameter_sets.observe(au);
    }
    gops
}

/// Decodes a contiguous run of GOPs in order, with a fresh front end per
/// GOP.
fn decode_range<F>(
    access_units: &[&[u8]],
    gops: &[Gop<'_>],
    pts_for: &F,
) -> Result<Vec<Frame>, Error>
where
    F: Fn(usize) -> Duration,
{
    let mut frames = Vec::new();
    for gop in gops {
        let mut frontend = Frontend::new();
        for (index, au) in access_units
            .iter()
            .enumerate()
            .take(gop.end)
            .skip(gop.start)
        {
            let au = *au;
            let pts = pts_for(index);
            // A fresh front end has no parameter sets. Usually the IDR
            // access unit repeats SPS/PPS itself (x264 does); if it does
            // not, prepend the latest sets carried earlier in the stream so
            // the GOP can decode on its own.
            if index == gop.start {
                if let Some(prefixed) = gop.parameter_sets.prefix(au) {
                    frames.extend(frontend.decode_access_unit(&prefixed, pts)?);
                    continue;
                }
            }
            frames.extend(frontend.decode_access_unit(au, pts)?);
        }
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MULTISLICE: &[u8] =
        include_bytes!("../../../tests/fixtures/openh264-256x128-cabac-2slice.h264");
    const CAMERA: &[u8] =
        include_bytes!("../../../tests/fixtures/tapo-1080p-cabac-8x8.h264");

    fn pts(index: usize) -> Duration {
        Duration::from_millis(index as u64 * 40)
    }

    fn sequential(data: &[u8]) -> Vec<Frame> {
        let mut frontend = Frontend::new();
        let mut frames = Vec::new();
        for (index, au) in annexb::access_units(data).into_iter().enumerate() {
            frames.extend(frontend.decode_access_unit(au, pts(index)).unwrap());
        }
        frames
    }

    fn assert_same(actual: &[Frame], expected: &[Frame]) {
        assert_eq!(actual.len(), expected.len(), "frame count");
        for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(a.pts, b.pts, "frame {index} pts");
            assert_eq!((a.width, a.height), (b.width, b.height), "frame {index} size");
            assert_eq!(a.planes, b.planes, "frame {index} pixels");
            assert_eq!(a.concealed_macroblocks, b.concealed_macroblocks);
        }
    }

    #[test]
    fn single_idr_streams_take_the_sequential_fallback() {
        let expected = sequential(MULTISLICE);
        assert_eq!(expected.len(), 3);
        for threads in [0, 1, 2, 8] {
            let got = decode_parallel_with_pts(MULTISLICE, threads, pts).unwrap();
            assert_same(&got, &expected);
        }
        let camera = sequential(CAMERA);
        let got = decode_parallel_with_pts(CAMERA, 2, pts).unwrap();
        assert_same(&got, &camera);
    }

    #[test]
    fn multiple_gops_decode_in_order_with_a_fresh_frontend_per_gop() {
        // Three copies of the three-picture stream: three IDR access units,
        // each starting its own GOP.
        let mut stream = Vec::new();
        for _ in 0..3 {
            stream.extend_from_slice(MULTISLICE);
        }
        let expected = sequential(&stream);
        assert_eq!(expected.len(), 9);
        for threads in [0, 1, 2, 3, 8] {
            let got = decode_parallel_with_pts(&stream, threads, pts).unwrap();
            assert_same(&got, &expected);
        }
    }

    #[test]
    fn gop_split_starts_a_new_group_at_each_idr() {
        let mut stream = Vec::new();
        for _ in 0..3 {
            stream.extend_from_slice(MULTISLICE);
        }
        let access_units = annexb::access_units(&stream);
        let gops = split_gops(&access_units);
        assert_eq!(gops.len(), 3);
        for gop in &gops {
            assert_eq!(gop.end - gop.start, 3);
            let first = access_units[gop.start];
            assert!(annexb::nal_units(first)
                .any(|nal| nal.first().is_some_and(|header| header & 0x1f == 5)));
        }
    }

    #[test]
    fn an_idr_without_parameter_sets_is_prefixed_for_its_own_gop() {
        // Take only the IDR access unit's slice NALs from a second copy and
        // strip SPS/PPS; a fresh GOP front end still has to decode it.
        let access_units = annexb::access_units(MULTISLICE);
        let idr = access_units[0];
        let mut stripped = Vec::new();
        for nal in annexb::nal_units(idr) {
            let kind = nal.first().map(|header| header & 0x1f);
            if !matches!(kind, Some(7 | 8)) {
                stripped.extend_from_slice(&[0, 0, 0, 1]);
                stripped.extend_from_slice(nal);
            }
        }
        let mut stream = Vec::new();
        stream.extend_from_slice(MULTISLICE);
        stream.extend_from_slice(&stripped);
        let expected = sequential(&stream);
        let got = decode_parallel_with_pts(&stream, 2, pts).unwrap();
        assert_same(&got, &expected);
    }

    fn annex_b(nal: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 0, 1];
        out.extend_from_slice(nal);
        out
    }

    #[test]
    fn a_later_gop_inherits_the_parameter_sets_most_recently_sent() {
        let sps1 = [0x67, 0x11, 0x22];
        let pps1 = [0x68, 0x33];
        let idr1 = [0x65, 0x80];
        let p1 = [0x41, 0x80];
        let sps2 = [0x67, 0x44, 0x55];
        let pps2 = [0x68, 0x66];
        let p2 = [0x41, 0x80];
        let idr2 = [0x65, 0x80];

        let mut first = annex_b(&sps1);
        first.extend_from_slice(&annex_b(&pps1));
        first.extend_from_slice(&annex_b(&idr1));
        let mut update = annex_b(&sps2);
        update.extend_from_slice(&annex_b(&pps2));
        update.extend_from_slice(&annex_b(&p2));
        let p1_au = annex_b(&p1);
        let stripped = annex_b(&idr2);
        let units: [&[u8]; 4] = [&first, &p1_au, &update, &stripped];

        let gops = split_gops(&units);
        assert_eq!(gops.len(), 2);
        assert_eq!((gops[0].start, gops[0].end), (0, 3));
        assert_eq!((gops[1].start, gops[1].end), (3, 4));
        assert_eq!(gops[1].parameter_sets.sps, Some(&sps2[..]));
        assert_eq!(gops[1].parameter_sets.pps, Some(&pps2[..]));

        let prefixed = gops[1].parameter_sets.prefix(&stripped).unwrap();
        let mut expected = annex_b(&sps2);
        expected.extend_from_slice(&annex_b(&pps2));
        expected.extend_from_slice(&stripped);
        assert_eq!(prefixed, expected);
    }

    #[test]
    fn prefix_only_adds_the_parameter_sets_the_unit_lacks() {
        let sps = [0x67, 0x11];
        let pps = [0x68, 0x22];
        let idr = [0x65, 0x80];
        let sets = ParameterSets {
            sps: Some(&sps),
            pps: Some(&pps),
        };

        let mut with_sps = annex_b(&sps);
        with_sps.extend_from_slice(&annex_b(&idr));
        let prefixed = sets.prefix(&with_sps).unwrap();
        let mut expected = annex_b(&pps);
        expected.extend_from_slice(&with_sps);
        assert_eq!(prefixed, expected);

        let mut both = annex_b(&sps);
        both.extend_from_slice(&annex_b(&pps));
        both.extend_from_slice(&annex_b(&idr));
        assert!(sets.prefix(&both).is_none());
    }
}
