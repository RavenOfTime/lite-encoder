//! H.265 reference pictures: the decoded picture buffer, the reference
//! picture set (spec 8.3.2), unavailable reference pictures (8.3.3) and
//! the reference picture lists (8.3.4).
//!
//! The buffer holds reference pictures only. Which pictures stay is
//! decided by each picture's reference picture set alone; output order is
//! the caller's job, so no picture is kept only for output.

use std::sync::Arc;

use crate::Error;
use crate::codec::h265::params::{Sps, StRefPicSet};
use crate::codec::h265::slice::{SliceHeader, SLICE_B, SLICE_I};

use super::motion_data::StoredMotion;

/// At most this many pictures are in the buffer, the current one included.
pub const MAX_PICTURES: usize = 16;

/// A decoded (or generated) picture kept for reference.
pub struct RefPicture {
    /// `PicOrderCntVal`.
    pub poc: i32,
    /// Coded size in luma samples.
    pub width: usize,
    pub height: usize,
    /// Y, Cb and Cr samples of the coded picture, before cropping.
    pub planes: [Vec<u8>; 3],
    pub strides: [usize; 3],
    /// Motion of each 16x16 block, read by temporal candidates (spec
    /// 8.5.3.2.8): the motion of the block's top-left 4x4 block, with each
    /// vector's reference picture order count and long-term flag resolved
    /// when the picture was decoded. Intra blocks hold no motion.
    pub col_motion: Vec<StoredMotion>,
    /// Blocks per row of `col_motion`.
    pub col_stride: usize,
}

impl RefPicture {
    /// A picture generated for a missing reference (spec 8.3.3.2): every
    /// sample 128 and every block intra, so it gives no temporal
    /// candidates.
    pub fn generated(poc: i32, width: usize, height: usize) -> RefPicture {
        let chroma_w = width / 2;
        let chroma_h = height / 2;
        let col_stride = width.div_ceil(16);
        let col_rows = height.div_ceil(16);
        RefPicture {
            poc,
            width,
            height,
            planes: [
                vec![128u8; width * height],
                vec![128u8; chroma_w * chroma_h],
                vec![128u8; chroma_w * chroma_h],
            ],
            strides: [width, chroma_w, chroma_w],
            col_motion: vec![StoredMotion::default(); col_stride * col_rows],
            col_stride,
        }
    }

    /// The motion stored for the 16x16 block covering luma `(x, y)`.
    pub fn col_motion_at(&self, x: usize, y: usize) -> StoredMotion {
        self.col_motion
            .get((y >> 4) * self.col_stride + (x >> 4))
            .copied()
            .unwrap_or_default()
    }
}

/// One picture in the buffer and how it is marked.
#[derive(Clone)]
pub struct DpbEntry {
    pub pic: Arc<RefPicture>,
    /// Marked "used for long-term reference"; otherwise short-term.
    pub long_term: bool,
}

/// One entry of a reference picture list.
#[derive(Clone)]
pub struct RefEntry {
    pub pic: Arc<RefPicture>,
    pub poc: i32,
    pub long_term: bool,
}

/// One long-term entry of the reference picture set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongTermPoc {
    /// `PocLtCurr` or `PocLtFoll`: the full order count when `msb_present`,
    /// else only its LSB.
    pub poc: i32,
    pub msb_present: bool,
}

/// The order counts of the five reference picture set lists (spec 8.3.2,
/// equations 8-5 and 8-6).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RpsPocs {
    pub st_curr_before: Vec<i32>,
    pub st_curr_after: Vec<i32>,
    pub st_foll: Vec<i32>,
    pub lt_curr: Vec<LongTermPoc>,
    pub lt_foll: Vec<LongTermPoc>,
}

impl RpsPocs {
    fn len(&self) -> usize {
        self.st_curr_before.len()
            + self.st_curr_after.len()
            + self.st_foll.len()
            + self.lt_curr.len()
            + self.lt_foll.len()
    }

    /// Derive the lists from the picture's first slice segment header.
    /// `poc` is the current `PicOrderCntVal`. An IDR picture has an empty
    /// set.
    pub fn from_header(
        sh: &SliceHeader,
        sps: &Sps,
        poc: i32,
        idr: bool,
    ) -> Result<RpsPocs, Error> {
        let mut out = RpsPocs::default();
        if idr {
            return Ok(out);
        }
        let st = short_term_set(sh, sps)?;
        let poc = i64::from(poc);
        let to_i32 = |value: i64| -> Result<i32, Error> {
            i32::try_from(value).map_err(|_| {
                Error::Decode("H.265 reference picture order count is out of range".into())
            })
        };
        for (i, &delta) in st.delta_poc_s0.iter().enumerate() {
            let value = to_i32(poc + i64::from(delta))?;
            if st.used_by_curr_pic_s0.get(i).copied().unwrap_or(false) {
                out.st_curr_before.push(value);
            } else {
                out.st_foll.push(value);
            }
        }
        for (i, &delta) in st.delta_poc_s1.iter().enumerate() {
            let value = to_i32(poc + i64::from(delta))?;
            if st.used_by_curr_pic_s1.get(i).copied().unwrap_or(false) {
                out.st_curr_after.push(value);
            } else {
                out.st_foll.push(value);
            }
        }

        let max_lsb = 1i64 << (u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4);
        for lt in long_term_refs(sh, sps)? {
            let entry = LongTermPoc {
                poc: to_i32(lt.order_count(poc, max_lsb))?,
                msb_present: lt.msb_cycle.is_some(),
            };
            if lt.used {
                out.lt_curr.push(entry);
            } else {
                out.lt_foll.push(entry);
            }
        }
        if out.len() >= MAX_PICTURES {
            return Err(Error::Decode(format!(
                "H.265 reference picture set has {} pictures; at most {} fit",
                out.len(),
                MAX_PICTURES - 1
            )));
        }
        Ok(out)
    }
}

/// One long-term entry of a slice header, before the current order count
/// is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LongTermRef {
    /// `PocLsbLt`.
    pub lsb: i64,
    /// `UsedByCurrPicLt`.
    pub used: bool,
    /// `DeltaPocMsbCycleLt` when `delta_poc_msb_present_flag` is 1.
    pub msb_cycle: Option<i64>,
}

impl LongTermRef {
    /// The entry's order count (spec 8.3.2, equation 8-5): the LSB alone,
    /// or the full count when the MSB cycle is present.
    pub fn order_count(&self, poc: i64, max_lsb: i64) -> i64 {
        match self.msb_cycle {
            Some(cycle) => self.lsb + poc - cycle * max_lsb - (poc & (max_lsb - 1)),
            None => self.lsb,
        }
    }
}

/// The long-term entries of a slice header, from the SPS candidates
/// (`lt_idx_sps`) and then the header's own (spec 7.4.7.1).
pub fn long_term_refs(sh: &SliceHeader, sps: &Sps) -> Result<Vec<LongTermRef>, Error> {
    let num_lt_sps = usize::from(sh.num_long_term_sps);
    let total = num_lt_sps + usize::from(sh.num_long_term_pics);
    let mut out = Vec::with_capacity(total);
    let mut delta_msb_cycle = 0i64;
    for i in 0..total {
        let (lsb, used) = if i < num_lt_sps {
            let idx = usize::from(sh.lt_idx_sps.get(i).copied().unwrap_or(0));
            let lsb = sps.lt_ref_pic_poc_lsb_sps.get(idx).copied().ok_or_else(|| {
                Error::Decode("H.265 lt_idx_sps names no SPS long-term picture".into())
            })?;
            let used = sps.used_by_curr_pic_lt_sps_flag.get(idx).copied().unwrap_or(0);
            (lsb, used != 0)
        } else {
            (
                sh.poc_lsb_lt.get(i).copied().unwrap_or(0),
                sh.used_by_curr_pic_lt_flag.get(i).copied().unwrap_or(0) != 0,
            )
        };
        let msb_present = sh.delta_poc_msb_present_flag.get(i).copied().unwrap_or(0) != 0;
        // DeltaPocMsbCycleLt accumulates within the SPS entries and within
        // the header entries (equation 7-52).
        let coded = i64::from(sh.delta_poc_msb_cycle_lt.get(i).copied().unwrap_or(0));
        delta_msb_cycle = if i == 0 || i == num_lt_sps {
            coded
        } else {
            delta_msb_cycle + coded
        };
        out.push(LongTermRef {
            lsb: i64::from(lsb),
            used,
            msb_cycle: msb_present.then_some(delta_msb_cycle),
        });
    }
    Ok(out)
}

/// The short-term set a slice header uses: its own, or the SPS set it
/// names.
pub fn short_term_set<'a>(sh: &'a SliceHeader, sps: &'a Sps) -> Result<&'a StRefPicSet, Error> {
    if sh.short_term_ref_pic_set_sps_flag == 0 {
        Ok(&sh.short_term_ref_pic_set)
    } else {
        sps.st_ref_pic_set
            .get(usize::from(sh.short_term_ref_pic_set_idx))
            .ok_or_else(|| {
                Error::Decode("H.265 short_term_ref_pic_set_idx names no SPS set".into())
            })
    }
}

/// The current picture's reference pictures after the set is applied.
#[derive(Clone, Default)]
pub struct CurrentRefs {
    pub st_curr_before: Vec<RefEntry>,
    pub st_curr_after: Vec<RefEntry>,
    pub lt_curr: Vec<RefEntry>,
}

/// What applying a reference picture set gives.
pub struct AppliedRps {
    /// The buffer after marking: every picture of the five lists, missing
    /// current references generated, everything else dropped.
    pub entries: Vec<DpbEntry>,
    pub refs: CurrentRefs,
    /// Order counts of the current references that were generated.
    pub generated: Vec<i32>,
}

/// Whether a long-term entry names `pic` (spec 8.3.2): on the full order
/// count when its MSB is present, else on the order count's LSB.
fn long_term_matches(entry: &LongTermPoc, pic: &RefPicture, max_lsb: i32) -> bool {
    if entry.msb_present {
        pic.poc == entry.poc
    } else {
        pic.poc & (max_lsb - 1) == entry.poc
    }
}

/// Find the picture a long-term entry names, mark it long-term and keep
/// it.
fn mark_long_term(
    entry: &LongTermPoc,
    marked: &mut [DpbEntry],
    keep: &mut [bool],
    max_lsb: i32,
) -> Option<Arc<RefPicture>> {
    let index = marked
        .iter()
        .position(|e| long_term_matches(entry, &e.pic, max_lsb))?;
    marked[index].long_term = true;
    keep[index] = true;
    Some(marked[index].pic.clone())
}

/// Find the short-term picture with order count `poc` and keep it.
fn keep_short_term(poc: i32, marked: &[DpbEntry], keep: &mut [bool]) -> Option<Arc<RefPicture>> {
    let index = marked
        .iter()
        .position(|e| !e.long_term && e.pic.poc == poc)?;
    keep[index] = true;
    Some(marked[index].pic.clone())
}

/// Apply a reference picture set to the buffer (spec 8.3.2 and 8.3.3).
///
/// Long-term entries match any picture in the buffer and mark it
/// long-term; short-term entries then match short-term pictures on their
/// order count. Pictures in no list are dropped. A current entry with no
/// picture is generated at `width` x `height`; a missing `Foll` entry is
/// ignored. A current reference of another size is an error.
pub fn apply_rps(
    entries: &[DpbEntry],
    rps: &RpsPocs,
    max_lsb: i32,
    width: usize,
    height: usize,
) -> Result<AppliedRps, Error> {
    let mut marked: Vec<DpbEntry> = entries.to_vec();
    let mut keep = vec![false; marked.len()];
    let mut refs = CurrentRefs::default();
    let mut generated = Vec::new();
    let mut added: Vec<DpbEntry> = Vec::new();

    let mut lt_curr: Vec<Option<Arc<RefPicture>>> = Vec::with_capacity(rps.lt_curr.len());
    for entry in &rps.lt_curr {
        lt_curr.push(mark_long_term(entry, &mut marked, &mut keep, max_lsb));
    }
    for entry in &rps.lt_foll {
        mark_long_term(entry, &mut marked, &mut keep, max_lsb);
    }

    let mut st_before = Vec::with_capacity(rps.st_curr_before.len());
    for &poc in &rps.st_curr_before {
        st_before.push((poc, keep_short_term(poc, &marked, &mut keep)));
    }
    let mut st_after = Vec::with_capacity(rps.st_curr_after.len());
    for &poc in &rps.st_curr_after {
        st_after.push((poc, keep_short_term(poc, &marked, &mut keep)));
    }
    for &poc in &rps.st_foll {
        keep_short_term(poc, &marked, &mut keep);
    }

    let mut resolve = |poc: i32,
                       found: Option<Arc<RefPicture>>,
                       long_term: bool|
     -> Result<RefEntry, Error> {
        let pic = match found {
            Some(pic) => pic,
            None => {
                let pic = Arc::new(RefPicture::generated(poc, width, height));
                generated.push(poc);
                added.push(DpbEntry {
                    pic: pic.clone(),
                    long_term,
                });
                pic
            }
        };
        if pic.width != width || pic.height != height {
            return Err(Error::Decode(format!(
                "H.265 reference picture {}x{} does not match the current {}x{} picture",
                pic.width, pic.height, width, height
            )));
        }
        Ok(RefEntry {
            poc: pic.poc,
            pic,
            long_term,
        })
    };
    for (poc, found) in st_before {
        refs.st_curr_before.push(resolve(poc, found, false)?);
    }
    for (poc, found) in st_after {
        refs.st_curr_after.push(resolve(poc, found, false)?);
    }
    for (entry, found) in rps.lt_curr.iter().zip(lt_curr) {
        refs.lt_curr.push(resolve(entry.poc, found, true)?);
    }

    let mut out: Vec<DpbEntry> = marked
        .into_iter()
        .zip(keep)
        .filter_map(|(entry, keep)| keep.then_some(entry))
        .collect();
    out.extend(added);
    if out.len() + 1 > MAX_PICTURES {
        return Err(Error::Decode(format!(
            "H.265 decoded picture buffer would hold {} pictures; at most {} fit",
            out.len() + 1,
            MAX_PICTURES
        )));
    }
    Ok(AppliedRps {
        entries: out,
        refs,
        generated,
    })
}

/// Build `RefPicList0` and `RefPicList1` for one slice (spec 8.3.4).
///
/// The temporary lists repeat the current references until they hold
/// `max(num_ref_idx_active, NumPicTotalCurr)` entries; list 0 starts with
/// `StCurrBefore`, list 1 with `StCurrAfter`. `list_entry_lX` picks from
/// them when `ref_pic_list_modification_flag_lX` is 1. I slices get empty
/// lists.
pub fn ref_pic_lists(sh: &SliceHeader, refs: &CurrentRefs) -> Result<[Vec<RefEntry>; 2], Error> {
    if sh.slice_type == SLICE_I {
        return Ok([Vec::new(), Vec::new()]);
    }
    let total = refs.st_curr_before.len() + refs.st_curr_after.len() + refs.lt_curr.len();
    if total == 0 {
        return Err(Error::Decode(
            "H.265 P or B slice has no current reference pictures".into(),
        ));
    }
    let build = |active: usize, first: &[RefEntry], second: &[RefEntry], modification: bool, entries: &[u16]| -> Result<Vec<RefEntry>, Error> {
        let temp_len = active.max(total);
        let mut temp: Vec<RefEntry> = Vec::with_capacity(temp_len);
        while temp.len() < temp_len {
            for entry in first.iter().chain(second).chain(&refs.lt_curr) {
                if temp.len() == temp_len {
                    break;
                }
                temp.push(entry.clone());
            }
        }
        let mut list = Vec::with_capacity(active);
        for r_idx in 0..active {
            let index = if modification {
                usize::from(entries.get(r_idx).copied().ok_or_else(|| {
                    Error::Decode("H.265 list_entry is missing".into())
                })?)
            } else {
                r_idx
            };
            list.push(temp.get(index).cloned().ok_or_else(|| {
                Error::Decode("H.265 list_entry is outside the reference picture set".into())
            })?);
        }
        Ok(list)
    };
    let l0_active = usize::from(sh.num_ref_idx_l0_active_minus1) + 1;
    let list0 = build(
        l0_active,
        &refs.st_curr_before,
        &refs.st_curr_after,
        sh.ref_pic_list_modification_flag_l0 != 0,
        &sh.list_entry_l0,
    )?;
    let list1 = if sh.slice_type == SLICE_B {
        let l1_active = usize::from(sh.num_ref_idx_l1_active_minus1) + 1;
        build(
            l1_active,
            &refs.st_curr_after,
            &refs.st_curr_before,
            sh.ref_pic_list_modification_flag_l1 != 0,
            &sh.list_entry_l1,
        )?
    } else {
        Vec::new()
    };
    Ok([list0, list1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::params::StRefPicSet;
    use crate::codec::h265::slice::SLICE_P;

    fn picture(poc: i32) -> Arc<RefPicture> {
        Arc::new(RefPicture::generated(poc, 16, 16))
    }

    fn entry(poc: i32, long_term: bool) -> DpbEntry {
        DpbEntry {
            pic: picture(poc),
            long_term,
        }
    }

    fn pocs(list: &[RefEntry]) -> Vec<i32> {
        list.iter().map(|e| e.poc).collect()
    }

    #[test]
    fn long_term_entries_match_on_lsb_or_full_order_count() {
        // MaxPicOrderCntLsb 16. Pictures 3 and 19 share LSB 3.
        let buffer = vec![entry(19, false), entry(3, false), entry(8, false)];
        // Without delta_poc_msb_present_flag the LSB alone matches, and the
        // first picture in the buffer with that LSB is taken.
        let rps = RpsPocs {
            lt_curr: vec![LongTermPoc {
                poc: 3,
                msb_present: false,
            }],
            ..RpsPocs::default()
        };
        let applied = apply_rps(&buffer, &rps, 16, 16, 16).unwrap();
        assert_eq!(pocs(&applied.refs.lt_curr), [19]);
        assert!(applied.refs.lt_curr[0].long_term);
        assert_eq!(applied.entries.len(), 1);
        assert!(applied.entries[0].long_term);
        assert!(applied.generated.is_empty());

        // With it, the full order count must match.
        let rps = RpsPocs {
            lt_curr: vec![LongTermPoc {
                poc: 3,
                msb_present: true,
            }],
            ..RpsPocs::default()
        };
        let applied = apply_rps(&buffer, &rps, 16, 16, 16).unwrap();
        assert_eq!(pocs(&applied.refs.lt_curr), [3]);

        // A long-term picture is no longer matched by a short-term entry.
        let buffer = vec![entry(8, true)];
        let rps = RpsPocs {
            st_curr_before: vec![8],
            ..RpsPocs::default()
        };
        let applied = apply_rps(&buffer, &rps, 16, 16, 16).unwrap();
        assert_eq!(applied.generated, [8]);
    }

    #[test]
    fn long_term_order_counts_from_the_header() {
        let sps = Sps {
            log2_max_pic_order_cnt_lsb_minus4: 0,
            lt_ref_pic_poc_lsb_sps: vec![5],
            used_by_curr_pic_lt_sps_flag: vec![1],
            ..Sps::default()
        };
        let sh = SliceHeader {
            short_term_ref_pic_set: StRefPicSet::default(),
            num_long_term_sps: 1,
            num_long_term_pics: 2,
            lt_idx_sps: vec![0, 0, 0],
            poc_lsb_lt: vec![0, 7, 9],
            used_by_curr_pic_lt_flag: vec![0, 1, 0],
            delta_poc_msb_present_flag: vec![0, 1, 1],
            delta_poc_msb_cycle_lt: vec![0, 1, 1],
            ..SliceHeader::default()
        };
        // POC 37: MSB 32, so cycle 1 gives 16 + 7 and cycle 1 + 1 gives
        // 0 + 9.
        let rps = RpsPocs::from_header(&sh, &sps, 37, false).unwrap();
        assert_eq!(
            rps.lt_curr,
            [
                LongTermPoc { poc: 5, msb_present: false },
                LongTermPoc { poc: 23, msb_present: true },
            ]
        );
        assert_eq!(rps.lt_foll, [LongTermPoc { poc: 9, msb_present: true }]);
    }

    #[test]
    fn missing_current_references_are_generated_and_foll_ignored() {
        let buffer = vec![entry(4, false), entry(2, false)];
        let rps = RpsPocs {
            st_curr_before: vec![4, 3],
            st_foll: vec![1],
            ..RpsPocs::default()
        };
        let applied = apply_rps(&buffer, &rps, 256, 16, 16).unwrap();
        assert_eq!(applied.generated, [3]);
        assert_eq!(pocs(&applied.refs.st_curr_before), [4, 3]);
        let kept: Vec<i32> = applied.entries.iter().map(|e| e.pic.poc).collect();
        assert_eq!(kept, [4, 3]);
        assert!(applied.refs.st_curr_before[1].pic.planes[0].iter().all(|&s| s == 128));
    }

    #[test]
    fn a_reference_of_another_size_is_an_error() {
        let buffer = vec![entry(4, false)];
        let rps = RpsPocs {
            st_curr_before: vec![4],
            ..RpsPocs::default()
        };
        assert!(apply_rps(&buffer, &rps, 256, 32, 16).is_err());
    }

    fn refs(before: &[i32], after: &[i32], lt: &[i32]) -> CurrentRefs {
        let make = |pocs: &[i32], long_term: bool| -> Vec<RefEntry> {
            pocs.iter()
                .map(|&poc| RefEntry {
                    pic: picture(poc),
                    poc,
                    long_term,
                })
                .collect()
        };
        CurrentRefs {
            st_curr_before: make(before, false),
            st_curr_after: make(after, false),
            lt_curr: make(lt, true),
        }
    }

    #[test]
    fn lists_repeat_when_more_indices_are_active_than_references() {
        let current = refs(&[8, 6], &[12], &[0]);
        let sh = SliceHeader {
            slice_type: SLICE_B,
            num_ref_idx_l0_active_minus1: 5,
            num_ref_idx_l1_active_minus1: 2,
            ..SliceHeader::default()
        };
        let [l0, l1] = ref_pic_lists(&sh, &current).unwrap();
        assert_eq!(pocs(&l0), [8, 6, 12, 0, 8, 6]);
        assert_eq!(pocs(&l1), [12, 8, 6]);
        assert!(l0[3].long_term);
        assert!(!l0[0].long_term);
    }

    #[test]
    fn list_modification_picks_from_the_temporary_list() {
        let current = refs(&[8, 6], &[12], &[]);
        let sh = SliceHeader {
            slice_type: SLICE_B,
            num_ref_idx_l0_active_minus1: 2,
            num_ref_idx_l1_active_minus1: 1,
            ref_pic_list_modification_flag_l0: 1,
            list_entry_l0: vec![2, 2, 0],
            ref_pic_list_modification_flag_l1: 1,
            list_entry_l1: vec![1, 0],
            ..SliceHeader::default()
        };
        let [l0, l1] = ref_pic_lists(&sh, &current).unwrap();
        assert_eq!(pocs(&l0), [12, 12, 8]);
        assert_eq!(pocs(&l1), [8, 12]);
    }

    #[test]
    fn a_p_slice_without_current_references_is_an_error() {
        let sh = SliceHeader {
            slice_type: SLICE_P,
            ..SliceHeader::default()
        };
        assert!(ref_pic_lists(&sh, &CurrentRefs::default()).is_err());
        let sh = SliceHeader {
            slice_type: SLICE_I,
            ..SliceHeader::default()
        };
        assert!(ref_pic_lists(&sh, &CurrentRefs::default()).is_ok());
    }
}
