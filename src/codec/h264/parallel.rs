//! GOP-parallel H.264 decode.
//!
//! An IDR picture starts an independent coded video sequence: nothing after
//! it refers to anything before it, `frame_num` restarts at zero and the
//! decoded picture buffer is emptied. That makes every access unit from one
//! IDR through the access unit before the next IDR a self-contained GOP, so
//! a fresh [`Frontend`] per GOP reproduces the sequential decoder's output
//! for that GOP bit for bit.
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
struct Gop {
    start: usize,
    end: usize,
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
    let parameter_sets = annexb::parameter_sets(data);

    if threads <= 1 || gops.len() <= 1 {
        return decode_range(&access_units, &gops, &parameter_sets, &pts_for);
    }

    let workers = threads.min(gops.len());
    let per_worker = gops.len().div_ceil(workers);
    let chunks: Vec<&[Gop]> = gops.chunks(per_worker).collect();
    let results: Vec<Result<Vec<Frame>, Error>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                let access_units = &access_units;
                let parameter_sets = &parameter_sets;
                let pts_for = &pts_for;
                scope.spawn(move || {
                    decode_range(access_units, chunk, parameter_sets, pts_for)
                })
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

/// Splits access units at IDR access units.
///
/// A stream without an IDR is one group and takes the sequential fallback.
fn split_gops(access_units: &[&[u8]]) -> Vec<Gop> {
    let mut gops: Vec<Gop> = Vec::new();
    for (index, au) in access_units.iter().enumerate() {
        let is_idr = annexb::nal_units(au)
            .any(|nal| nal.first().is_some_and(|header| header & 0x1f == 5));
        if is_idr || gops.is_empty() {
            gops.push(Gop {
                start: index,
                end: index + 1,
            });
        } else if let Some(last) = gops.last_mut() {
            last.end = index + 1;
        }
    }
    gops
}

/// Decodes a contiguous run of GOPs in order, with a fresh front end per
/// GOP.
fn decode_range<F>(
    access_units: &[&[u8]],
    gops: &[Gop],
    parameter_sets: &[u8],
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
            // not, prepend the stream's first set so the GOP can decode on
            // its own.
            if index == gop.start && !has_parameter_sets(au) && !parameter_sets.is_empty() {
                let mut prefixed = Vec::with_capacity(parameter_sets.len() + au.len());
                prefixed.extend_from_slice(parameter_sets);
                prefixed.extend_from_slice(au);
                frames.extend(frontend.decode_access_unit(&prefixed, pts)?);
            } else {
                frames.extend(frontend.decode_access_unit(au, pts)?);
            }
        }
    }
    Ok(frames)
}

fn has_parameter_sets(access_unit: &[u8]) -> bool {
    let mut sps = false;
    let mut pps = false;
    for nal in annexb::nal_units(access_unit) {
        match nal.first().map(|header| header & 0x1f) {
            Some(7) => sps = true,
            Some(8) => pps = true,
            _ => {}
        }
    }
    sps && pps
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
}
