//! Picture order count and display order, spec 8.3.1.
//!
//! Decision 3: IRAP pictures are types 16 to 23. `NoRaslOutputFlag` is 1
//! for IDR and BLA pictures, and for a CRA that is the first picture of the
//! stream or the first after an end of sequence NAL unit. All arithmetic is
//! `i64` so a hostile stream cannot wrap into a wrong display order.

use std::collections::HashSet;

use crate::Error;

use super::nal::{is_bla, is_cra, is_idr, is_irap, is_radl, is_rasl, is_slnr};

/// What one picture's first slice header says about its order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub nal_unit_type: u8,
    pub temporal_id: u8,
    pub slice_pic_order_cnt_lsb: u16,
    pub pic_output_flag: bool,
    /// Whether an end of sequence NAL unit appeared before this picture and
    /// after the previous picture.
    pub first_after_eos: bool,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    /// Whether this is the first picture of the stream. Derived by the
    /// caller from list position when false; tests may set it explicitly.
    pub first_in_stream: bool,
}

/// Where one picture sits in display order and whether a decoder outputs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    /// Display position among pictures, counted from 0.
    pub position: usize,
    pub output: bool,
    pub sequence: u64,
    pub order_count: i64,
    pub no_rasl_output_flag: bool,
}

/// Compute each picture's display position and output flag.
///
/// Two pictures with the same sequence and order count are an error: a
/// wrong order is never put out silently.
pub fn display_order(pictures: &[Picture]) -> Result<Vec<Placement>, Error> {
    let mut sequence: u64 = 0;
    let mut prev_tid0: Option<(i64, i64)> = None;
    let mut rasl_not_output = false;
    let mut seen: HashSet<(u64, i64)> = HashSet::new();
    let mut placements = Vec::with_capacity(pictures.len());

    for (index, picture) in pictures.iter().enumerate() {
        let kind = picture.nal_unit_type;
        let irap = is_irap(kind);
        let idr = is_idr(kind);
        let bla = is_bla(kind);
        let cra = is_cra(kind);
        let rasl = is_rasl(kind);
        let radl = is_radl(kind);
        let slnr = is_slnr(kind);
        let first = picture.first_in_stream || index == 0;

        let no_rasl_output_flag =
            if idr || bla { true } else if cra { first || picture.first_after_eos } else { false };

        if irap {
            rasl_not_output = no_rasl_output_flag;
        }
        if irap && no_rasl_output_flag {
            sequence += 1;
        }

        let lsb = if idr {
            0
        } else {
            i64::from(picture.slice_pic_order_cnt_lsb)
        };
        let msb = if irap && no_rasl_output_flag {
            0
        } else {
            let (prev_lsb, prev_msb) = prev_tid0.unwrap_or((0, 0));
            let max_lsb = 1i64
                << (u32::from(picture.log2_max_pic_order_cnt_lsb_minus4) + 4);
            if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb + max_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb - max_lsb
            } else {
                prev_msb
            }
        };
        let order_count = msb + lsb;

        if !seen.insert((sequence, order_count)) {
            return Err(Error::Demux(format!(
                "two pictures share sequence {sequence} order count {order_count}"
            )));
        }

        let output = picture.pic_output_flag && !(rasl && rasl_not_output);

        if picture.temporal_id == 0 && !rasl && !radl && !slnr {
            prev_tid0 = Some((lsb, msb));
        }

        placements.push(Placement {
            position: 0,
            output,
            sequence,
            order_count,
            no_rasl_output_flag,
        });
    }

    let mut indices: Vec<usize> = (0..pictures.len()).collect();
    indices.sort_by_key(|&index| {
        (placements[index].sequence, placements[index].order_count)
    });
    for (position, &index) in indices.iter().enumerate() {
        placements[index].position = position;
    }
    Ok(placements)
}
