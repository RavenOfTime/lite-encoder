//! `st_ref_pic_set()`: which pictures around the current one stay in the
//! decoded picture buffer, by their distance in picture order count.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.7 (syntax) and 7.4.8
//! (semantics).

use super::bits::Bits;
use crate::Error;

/// A short-term reference picture set, as coded and as derived.
#[derive(Debug, Clone, Default)]
pub struct StRefPicSet {
    pub inter_ref_pic_set_prediction_flag: u8,
    pub delta_idx_minus1: u8,
    pub delta_rps_sign: u8,
    pub abs_delta_rps_minus1: u16,
    pub used_by_curr_pic_flag: Vec<u8>,
    pub use_delta_flag: Vec<u8>,
    /// `NumNegativePics` and `NumPositivePics`: derived when the set is
    /// predicted, coded otherwise.
    pub num_negative_pics: u8,
    pub num_positive_pics: u8,
    /// The distances and flags of a set that is coded directly. For a
    /// predicted set they hold what would code the same set directly.
    pub delta_poc_s0_minus1: Vec<u16>,
    pub used_by_curr_pic_s0_flag: Vec<u8>,
    pub delta_poc_s1_minus1: Vec<u16>,
    pub used_by_curr_pic_s1_flag: Vec<u8>,
    /// `DeltaPocS0`: below 0, the closest picture first.
    pub delta_poc_s0: Vec<i32>,
    /// `DeltaPocS1`: above 0, the closest picture first.
    pub delta_poc_s1: Vec<i32>,
    pub used_by_curr_pic_s0: Vec<bool>,
    pub used_by_curr_pic_s1: Vec<bool>,
}

/// One picture of a set: its `DeltaPoc` and whether the current picture may
/// refer to it.
type Entry = (i32, bool);

/// No two pictures the decoding process compares are further apart (8.3.1,
/// the range of `DiffPicOrderCnt`).
const MAX_DELTA_POC: i32 = 1 << 15;

/// `st_ref_pic_set(stRpsIdx)` (7.3.7).
///
/// `previous` holds the sets of the SPS that come before this one; for a set
/// in a slice header, where `st_rps_idx` is `num_short_term_ref_pic_sets`,
/// that is all of them. `max_dec_pic_buffering_minus1` is that of the highest
/// sub-layer: no set has more pictures.
pub fn parse_st_ref_pic_set(
    bits: &mut Bits,
    st_rps_idx: usize,
    num_short_term_ref_pic_sets: usize,
    previous: &[StRefPicSet],
    max_dec_pic_buffering_minus1: u8,
) -> Result<StRefPicSet, Error> {
    let mut set = StRefPicSet::default();
    if st_rps_idx != 0 {
        set.inter_ref_pic_set_prediction_flag = bits.flag("inter_ref_pic_set_prediction_flag")?;
    }
    let most = u32::from(max_dec_pic_buffering_minus1);
    let (s0, s1) = if set.inter_ref_pic_set_prediction_flag != 0 {
        predicted(bits, st_rps_idx, num_short_term_ref_pic_sets, previous, &mut set)?
    } else {
        let negative = bits.ue_in("num_negative_pics", &[], 0..=most)?;
        let positive = bits.ue_in("num_positive_pics", &[], 0..=most - negative)?;
        let s0 = one_side(bits, negative, -1, "delta_poc_s0_minus1", "used_by_curr_pic_s0_flag")?;
        let s1 = one_side(bits, positive, 1, "delta_poc_s1_minus1", "used_by_curr_pic_s1_flag")?;
        (s0, s1)
    };
    if s0.len() + s1.len() > most as usize {
        return Err(Error::Demux(format!(
            "H.265 st_ref_pic_set({st_rps_idx}) has {} pictures, the buffer holds {most}",
            s0.len() + s1.len()
        )));
    }
    if let Some(&(poc, _)) = s0.iter().chain(&s1).find(|(poc, _)| poc.abs() > MAX_DELTA_POC) {
        return Err(Error::Demux(format!(
            "H.265 st_ref_pic_set({st_rps_idx}) has a picture order count difference of {poc}"
        )));
    }
    set.num_negative_pics = s0.len() as u8;
    set.num_positive_pics = s1.len() as u8;
    set.delta_poc_s0_minus1 = coded_distances(&s0);
    set.delta_poc_s1_minus1 = coded_distances(&s1);
    set.used_by_curr_pic_s0_flag = s0.iter().map(|&(_, used)| u8::from(used)).collect();
    set.used_by_curr_pic_s1_flag = s1.iter().map(|&(_, used)| u8::from(used)).collect();
    (set.delta_poc_s0, set.used_by_curr_pic_s0) = s0.into_iter().unzip();
    (set.delta_poc_s1, set.used_by_curr_pic_s1) = s1.into_iter().unzip();
    Ok(set)
}

/// The pictures on one side of the current one, each coded as its distance
/// from the one before it (equations 7-65 to 7-70). `sign` is -1 for the
/// pictures before the current one and 1 for those after it.
fn one_side(
    bits: &mut Bits,
    count: u32,
    sign: i32,
    distance: &'static str,
    used: &str,
) -> Result<Vec<Entry>, Error> {
    let mut delta_poc = 0;
    (0..count as usize)
        .map(|i| {
            let step = bits.ue_in(distance, &[i], 0..=0x7fff)? as i32 + 1;
            delta_poc += sign * step;
            Ok((delta_poc, bits.flag_subs(used, &[i])? != 0))
        })
        .collect()
}

/// A set coded as the change from an earlier one: both sides of the current
/// picture (equations 7-59 to 7-62).
fn predicted(
    bits: &mut Bits,
    st_rps_idx: usize,
    num_short_term_ref_pic_sets: usize,
    previous: &[StRefPicSet],
    set: &mut StRefPicSet,
) -> Result<(Vec<Entry>, Vec<Entry>), Error> {
    if st_rps_idx == num_short_term_ref_pic_sets {
        set.delta_idx_minus1 =
            bits.ue_in("delta_idx_minus1", &[], 0..=st_rps_idx as u32 - 1)? as u8;
    }
    let source_idx = st_rps_idx - (usize::from(set.delta_idx_minus1) + 1);
    let source = previous.get(source_idx).ok_or_else(|| {
        Error::Demux(format!("H.265 st_ref_pic_set({source_idx}) is not available"))
    })?;
    set.delta_rps_sign = bits.flag("delta_rps_sign")?;
    set.abs_delta_rps_minus1 = bits.ue_in("abs_delta_rps_minus1", &[], 0..=0x7fff)? as u16;
    let magnitude = i32::from(set.abs_delta_rps_minus1) + 1;
    let delta_rps = if set.delta_rps_sign != 0 { -magnitude } else { magnitude };

    // The pictures of the source set and, last, its own current picture, in
    // the order of the flags.
    let mut moved: Vec<(i32, Entry)> = Vec::new();
    let sources = source.delta_poc_s0.iter().chain(&source.delta_poc_s1).chain(&[0]);
    for (j, &source_poc) in sources.enumerate() {
        let used = bits.flag_subs("used_by_curr_pic_flag", &[j])?;
        let keep = if used != 0 { 1 } else { bits.flag_subs("use_delta_flag", &[j])? };
        set.used_by_curr_pic_flag.push(used);
        set.use_delta_flag.push(keep);
        if keep != 0 {
            moved.push((source_poc, (source_poc + delta_rps, used != 0)));
        }
    }
    // The loops of equations 7-61 and 7-62 walk the source pictures away
    // from the current picture's side, which is by falling order count for
    // the pictures before the current one and by rising order count for those
    // after it. A picture at distance 0 would be the current one itself.
    moved.sort_by_key(|&(source_poc, _)| source_poc);
    let entries = moved.iter().map(|&(_, entry)| entry);
    let after: Vec<Entry> = entries.clone().filter(|&(poc, _)| poc > 0).collect();
    let before: Vec<Entry> = entries.rev().filter(|&(poc, _)| poc < 0).collect();
    Ok((before, after))
}

/// `delta_poc_sX_minus1` for pictures at these distances. Each is further
/// away than the one before it and within [`MAX_DELTA_POC`].
fn coded_distances(entries: &[Entry]) -> Vec<u16> {
    let mut previous = 0;
    entries
        .iter()
        .map(|&(poc, _)| {
            let step = (poc - previous).abs();
            previous = poc;
            (step - 1) as u16
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    fn direct(before: &[(u32, u32)], after: &[(u32, u32)]) -> BitWriter {
        let mut w = BitWriter::new();
        w.ue(before.len() as u32).ue(after.len() as u32);
        for &(distance, used) in before.iter().chain(after) {
            w.ue(distance - 1).bit(used);
        }
        w
    }

    fn parse(w: &BitWriter, idx: usize, num: usize, sets: &[StRefPicSet]) -> Result<StRefPicSet, Error> {
        parse_st_ref_pic_set(&mut Bits::new(&w.finish(), false), idx, num, sets, 6)
    }

    /// Pictures at -1, -3, -8 (not used) and +2, +6 (not used).
    fn source() -> StRefPicSet {
        parse(&direct(&[(1, 1), (2, 1), (5, 0)], &[(2, 1), (4, 0)]), 0, 1, &[]).unwrap()
    }

    #[test]
    fn distances_add_up_away_from_the_picture() {
        let set = source();
        assert_eq!(set.delta_poc_s0, [-1, -3, -8]);
        assert_eq!(set.delta_poc_s1, [2, 6]);
        assert_eq!(set.used_by_curr_pic_s0, [true, true, false]);
        assert_eq!(set.used_by_curr_pic_s1, [true, false]);
        assert_eq!(set.delta_poc_s0_minus1, [0, 1, 4]);
        assert_eq!(set.used_by_curr_pic_s1_flag, [1, 0]);
    }

    /// The three loops of equations 7-61 and 7-62 as the standard writes
    /// them, to compare the sorted form with.
    fn as_the_standard_writes_it(
        source: &StRefPicSet,
        delta_rps: i32,
        used: &[bool],
        keep: &[bool],
    ) -> [Vec<Entry>; 2] {
        let (s0, s1) = (&source.delta_poc_s0, &source.delta_poc_s1);
        let all = s0.len() + s1.len();
        let mut out = [Vec::new(), Vec::new()];
        let mut take = |side: usize, poc: i32, j: usize| {
            if (if side == 0 { poc < 0 } else { poc > 0 }) && keep[j] {
                out[side].push((poc, used[j]));
            }
        };
        (0..s1.len()).rev().for_each(|j| take(0, s1[j] + delta_rps, s0.len() + j));
        take(0, delta_rps, all);
        (0..s0.len()).for_each(|j| take(0, s0[j] + delta_rps, j));
        (0..s0.len()).rev().for_each(|j| take(1, s0[j] + delta_rps, j));
        take(1, delta_rps, all);
        (0..s1.len()).for_each(|j| take(1, s1[j] + delta_rps, s0.len() + j));
        out
    }

    #[test]
    fn every_prediction_follows_the_equations() {
        let source = source();
        let mut parsed = 0;
        for delta_rps in (-10..=10i32).filter(|&d| d != 0) {
            // Each of the six flags pairs: used, kept only, or dropped.
            for choice in 0..3usize.pow(6) {
                let state = |j: usize| choice / 3usize.pow(j as u32) % 3;
                let used: Vec<bool> = (0..6).map(|j| state(j) == 0).collect();
                let keep: Vec<bool> = (0..6).map(|j| state(j) < 2).collect();
                let mut w = BitWriter::new();
                w.bit(1).bit(u32::from(delta_rps < 0)).ue(delta_rps.unsigned_abs() - 1);
                for j in 0..6 {
                    w.bit(u32::from(used[j]));
                    if !used[j] {
                        w.bit(u32::from(keep[j]));
                    }
                }
                let set = parse(&w, 1, 2, std::slice::from_ref(&source)).unwrap();
                let [s0, s1] = as_the_standard_writes_it(&source, delta_rps, &used, &keep);
                let got = |poc: &[i32], used: &[bool]| -> Vec<Entry> {
                    poc.iter().copied().zip(used.iter().copied()).collect()
                };
                assert_eq!(got(&set.delta_poc_s0, &set.used_by_curr_pic_s0), s0);
                assert_eq!(got(&set.delta_poc_s1, &set.used_by_curr_pic_s1), s1);
                parsed += 1;
            }
        }
        assert_eq!(parsed, 20 * 729);
    }

    #[test]
    fn a_slice_names_the_set_it_starts_from() {
        let other = parse(&direct(&[(4, 1)], &[]), 0, 1, &[]).unwrap();
        let sets = [source(), other];
        let mut w = BitWriter::new();
        // One set back from index 2 is the second: -4 becomes -5, and the
        // picture it belongs to is at -1.
        w.bit(1).ue(0).bit(1).ue(0).bit(1).bit(1);
        let set = parse(&w, 2, 2, &sets).unwrap();
        assert_eq!(set.delta_poc_s0, [-1, -5]);
        assert_eq!(set.delta_poc_s0_minus1, [0, 3]);
        // Three back is before the first.
        let mut w = BitWriter::new();
        w.bit(1).ue(2).bit(1).ue(0).bit(1).bit(1);
        assert!(parse(&w, 2, 2, &sets).is_err());
    }

    #[test]
    fn sets_larger_than_the_buffer_are_refused() {
        // The buffer holds 6 pictures besides the current one.
        let side = [(1, 1); 7];
        assert!(parse(&direct(&side[..6], &[]), 0, 1, &[]).is_ok());
        assert!(parse(&direct(&side[..7], &[]), 0, 1, &[]).is_err());
        assert!(parse(&direct(&side[..3], &side[..4]), 0, 1, &[]).is_err());
        // Six pictures and the one they belong to, all kept, are seven.
        let full = parse(&direct(&side[..6], &[]), 0, 1, &[]).unwrap();
        let mut w = BitWriter::new();
        w.bit(1).bit(1).ue(0).u(7, 0x7f);
        assert!(parse(&w, 1, 2, &[full]).is_err());
    }

    #[test]
    fn distances_past_the_order_count_range_are_refused() {
        assert!(parse(&direct(&[(1 << 15, 1)], &[]), 0, 1, &[]).is_ok());
        assert!(parse(&direct(&[(1 << 15, 1), (1, 1)], &[]), 0, 1, &[]).is_err());
        assert!(parse(&direct(&[((1 << 15) + 1, 1)], &[]), 0, 1, &[]).is_err());
    }
}
