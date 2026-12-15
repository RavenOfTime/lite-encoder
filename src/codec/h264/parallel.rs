//! GOP-parallel H.264 decode.
//!
//! An IDR picture starts an independent coded video sequence: nothing after
//! it refers to anything before it, `frame_num` restarts at zero and the
//! decoded picture buffer is emptied. That makes every access unit from one
//! IDR through the access unit before the next IDR a self-contained GOP, so
//! a fresh [`Frontend`] per GOP reproduces the sequential decoder's output
//! for that GOP bit for bit.
//!
//! A fresh front end starts without parameter sets. Each GOP receives every
//! SPS and PPS carried earlier in the stream, keyed by NAL type and ID, and
//! registers them before decoding, so an IDR access unit that does not
//! repeat some of them still finds them. Sets carried by an access unit
//! itself replace inherited sets with the same ID.
//!
//! Within a GOP, the decoder hands pictures out in display order, using the
//! picture order counts. B pictures never cross an IDR, so concatenating the
//! GOP results in GOP order is the complete output in display order, with
//! timestamps assigned by each access unit's display position.

use std::collections::BTreeMap;
use std::time::Duration;

use h264_reader::nal::{Nal, RefNal};
use h264_reader::rbsp::BitRead;

use crate::media::{Decoder, Frame};
use crate::Error;

use super::annexb;
use super::decoder::Frontend;
use super::output::OutputDelay;

/// One GOP's slice of the access-unit index list, inclusive start and
/// exclusive end. Access units are contiguous within a GOP.
#[derive(Debug, Clone)]
struct Gop<'a> {
    start: usize,
    end: usize,
    /// Parameter sets in effect from earlier in the stream at this GOP's
    /// first access unit, keyed by NAL type and ID.
    parameter_sets: ParameterSets<'a>,
}

/// Parameter sets seen earlier in the stream, keyed by NAL unit type and
/// parameter set ID.
///
/// A fresh front end per GOP has no parameter sets of its own. When a GOP's
/// IDR access unit does not repeat some of them, it inherits what earlier
/// access units carried, by ID. The inner map is ordered by key, so every
/// SPS (type 7) precedes every PPS (type 8) when the sets are written out.
/// That order matters because parsing a PPS needs its SPS registered
/// already.
#[derive(Debug, Clone, Default)]
struct ParameterSets<'a> {
    sets: BTreeMap<(u8, u32), &'a [u8]>,
}

/// The (NAL type, parameter set ID) key of an SPS or PPS NAL, or `None`
/// for any other NAL or when the ID cannot be read.
fn parameter_set_key(nal: &[u8]) -> Option<(u8, u32)> {
    let kind = *nal.first()? & 0x1f;
    if kind != 7 && kind != 8 {
        return None;
    }
    let mut bits = RefNal::new(nal, &[], true).rbsp_bits();
    if kind == 7 {
        bits.skip(24, "profile and level").ok()?;
    }
    let id = bits.read_ue("parameter_set_id").ok()?;
    Some((kind, id))
}

impl<'a> ParameterSets<'a> {
    /// Records every SPS or PPS NAL that `access_unit` carries, replacing
    /// an earlier set with the same type and ID.
    fn observe(&mut self, access_unit: &'a [u8]) {
        for nal in annexb::nal_units(access_unit) {
            if let Some(key) = parameter_set_key(nal) {
                self.sets.insert(key, nal);
            }
        }
    }

    /// Every recorded parameter set in Annex B form.
    fn to_annex_b(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for nal in self.sets.values() {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
        }
        out
    }
}

/// Decodes an Annex B stream using up to `threads` workers.
///
/// `threads == 0` means one worker per available CPU. A stream with fewer
/// than two GOPs (all the checked-in fixtures have a single IDR) runs the
/// sequential path, which is also the exact output the parallel path must
/// reproduce.
///
/// Timestamps are synthesized from the picture's display position, using
/// the SPS VUI frame rate when present, otherwise 25 fps, the same formula
/// as the Annex B demuxer.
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
    let order = annexb::presentation_order(&access_units)?;
    let gops = split_gops(&access_units);

    if threads <= 1 || gops.len() <= 1 {
        return decode_range(&access_units, &gops, &order, &pts_for, None);
    }

    let workers = threads.min(gops.len());
    let per_worker = gops.len().div_ceil(workers);
    let chunks: Vec<&[Gop<'_>]> = gops.chunks(per_worker).collect();
    let results: Vec<Result<Vec<Frame>, Error>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                let access_units = &access_units;
                let order = &order;
                let pts_for = &pts_for;
                scope.spawn(move || decode_range(access_units, chunk, order, pts_for, None))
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
/// each GOP inherits from earlier in the stream, keyed by NAL type and ID.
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
                parameter_sets: parameter_sets.clone(),
            });
        } else if let Some(last) = gops.last_mut() {
            last.end = index + 1;
        }
        // Parameter sets carried by this unit are part of the unit itself,
        // so they are only inherited by later GOPs.
        parameter_sets.observe(au);
    }
    gops
}

/// Decodes a contiguous run of GOPs in order, with a fresh front end per
/// GOP started from the parameter sets inherited from earlier in the
/// stream.
fn decode_range<F>(
    access_units: &[&[u8]],
    gops: &[Gop<'_>],
    order: &[usize],
    pts_for: &F,
    forced_delay: Option<OutputDelay>,
) -> Result<Vec<Frame>, Error>
where
    F: Fn(usize) -> Duration,
{
    let mut frames = Vec::new();
    for gop in gops {
        let mut frontend = Frontend::new();
        #[cfg(test)]
        if let Some(delay) = forced_delay {
            frontend.force_delay(delay);
        }
        #[cfg(not(test))]
        let _ = forced_delay;
        // A fresh front end has no parameter sets. Register the sets
        // carried earlier in the stream, keyed by type and ID, so the GOP
        // can decode on its own; sets carried by its own access units
        // replace the inherited ones with the same ID as they are parsed.
        frontend.parse_access_unit(&gop.parameter_sets.to_annex_b())?;
        for (index, au) in access_units
            .iter()
            .enumerate()
            .take(gop.end)
            .skip(gop.start)
        {
            let au = *au;
            let pts = pts_for(order[index]);
            frames.extend(frontend.decode_access_unit(au, pts)?);
        }
        frames.extend(frontend.flush()?);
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
        frames.extend(frontend.flush().unwrap());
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
    fn each_gop_flushes_pictures_held_by_its_output_delay() {
        let units = annexb::access_units(MULTISLICE);
        let order = annexb::presentation_order(&units).unwrap();
        let gops = split_gops(&units);
        let delay = OutputDelay {
            depth: 1,
            release_next: false,
        };
        let frames = decode_range(&units, &gops, &order, &pts, Some(delay)).unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(
            frames.iter().map(|frame| frame.pts).collect::<Vec<_>>(),
            vec![pts(0), pts(1), pts(2)]
        );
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

    /// Re-IDs a parameter set NAL from ID 0 to ID 1.
    fn with_id_one(nal: &[u8], id_offset: usize) -> Vec<u8> {
        let id_bit = id_offset * 8;
        assert!(
            nal[id_offset] & 0x80 != 0,
            "parameter set ID does not start with a 1 bit"
        );
        let mut bits = Vec::with_capacity(nal.len() * 8 + 2);
        for byte in &nal[..id_offset] {
            for shift in (0..8).rev() {
                bits.push((byte >> shift) & 1);
            }
        }
        bits.extend_from_slice(&[0, 1, 0]);
        for bit in (id_bit + 1)..nal.len() * 8 {
            bits.push((nal[bit / 8] >> (7 - bit % 8)) & 1);
        }
        while bits.len() % 8 != 0 {
            bits.push(0);
        }
        bits.chunks(8)
            .map(|chunk| chunk.iter().fold(0u8, |acc, &bit| (acc << 1) | bit))
            .collect()
    }

    /// Splits `MULTISLICE`'s first access unit into its raw SPS, raw PPS
    /// and Annex B IDR slices, plus the Annex B later access units.
    fn multislice_parts() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let units = annexb::access_units(MULTISLICE);
        let mut sps = Vec::new();
        let mut pps = Vec::new();
        let mut idr = Vec::new();
        for nal in annexb::nal_units(units[0]) {
            match nal.first().map(|header| header & 0x1f) {
                Some(7) => sps = nal.to_vec(),
                Some(8) => pps = nal.to_vec(),
                Some(5) => idr.extend_from_slice(&annex_b(nal)),
                _ => {}
            }
        }
        let mut rest = Vec::new();
        for unit in &units[1..] {
            rest.extend_from_slice(unit);
        }
        (sps, pps, idr, rest)
    }

    fn assert_parallel_matches_sequential(stream: &[u8]) {
        let expected = sequential(stream);
        assert_eq!(expected.len(), 4);
        for threads in [1, 2, 8] {
            let got = decode_parallel_with_pts(stream, threads, pts).unwrap();
            assert_same(&got, &expected);
        }
    }

    #[test]
    fn later_idr_inherits_an_earlier_pps_id_from_a_multi_pps_gop() {
        let (sps, pps, idr, rest) = multislice_parts();
        let pps1 = with_id_one(&pps, 1);
        let mut stream = annex_b(&sps);
        stream.extend_from_slice(&annex_b(&pps));
        stream.extend_from_slice(&annex_b(&pps1));
        stream.extend_from_slice(&idr);
        stream.extend_from_slice(&rest);
        stream.extend_from_slice(&idr);
        assert_parallel_matches_sequential(&stream);
    }

    #[test]
    fn later_idr_with_a_different_pps_inherits_the_pps_its_slices_use() {
        let (_, pps, idr, _) = multislice_parts();
        let pps1 = with_id_one(&pps, 1);
        let mut stream = MULTISLICE.to_vec();
        stream.extend_from_slice(&annex_b(&pps1));
        stream.extend_from_slice(&idr);
        assert_parallel_matches_sequential(&stream);
    }

    #[test]
    fn later_idr_inherits_an_earlier_sps_id_from_a_multi_sps_gop() {
        let (sps, pps, idr, rest) = multislice_parts();
        let sps1 = with_id_one(&sps, 4);
        let mut stream = annex_b(&sps);
        stream.extend_from_slice(&annex_b(&sps1));
        stream.extend_from_slice(&annex_b(&pps));
        stream.extend_from_slice(&idr);
        stream.extend_from_slice(&rest);
        stream.extend_from_slice(&idr);
        assert_parallel_matches_sequential(&stream);
    }

    #[test]
    fn later_idr_with_a_different_sps_inherits_the_sps_its_pps_uses() {
        let (sps, _, idr, _) = multislice_parts();
        let sps1 = with_id_one(&sps, 4);
        let mut stream = MULTISLICE.to_vec();
        stream.extend_from_slice(&annex_b(&sps1));
        stream.extend_from_slice(&idr);
        assert_parallel_matches_sequential(&stream);
    }

    #[test]
    fn a_later_gop_inherits_the_parameter_sets_most_recently_sent() {
        let sps1 = [0x67, 0x64, 0x00, 0x28, 0x91];
        let pps1 = [0x68, 0xb3];
        let idr1 = [0x65, 0x80];
        let p1 = [0x41, 0x80];
        let sps2 = [0x67, 0x64, 0x00, 0x28, 0xa2];
        let pps2 = [0x68, 0xe6];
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
        let mut expected = annex_b(&sps2);
        expected.extend_from_slice(&annex_b(&pps2));
        assert_eq!(gops[1].parameter_sets.to_annex_b(), expected);
    }

    #[test]
    fn parameter_sets_are_keyed_by_type_and_id() {
        let (sps, pps0, _, _) = multislice_parts();
        let pps1 = with_id_one(&pps0, 1);
        let mut new_pps0 = pps0.clone();
        *new_pps0.last_mut().unwrap() ^= 0x40;
        assert_ne!(new_pps0, pps0);

        let mut first = annex_b(&sps);
        first.extend_from_slice(&annex_b(&pps0));
        let second = annex_b(&pps1);
        let third = annex_b(&new_pps0);

        let mut sets = ParameterSets::default();
        sets.observe(&first);
        sets.observe(&second);
        sets.observe(&third);

        let mut expected = annex_b(&sps);
        expected.extend_from_slice(&annex_b(&new_pps0));
        // Re-IDing PPS 1 pads it with an all-zero final byte, which the
        // Annex B NAL scanner trims.
        expected.extend_from_slice(&annex_b(&pps1[..pps1.len() - 1]));
        assert_eq!(sets.to_annex_b(), expected);
    }
}
