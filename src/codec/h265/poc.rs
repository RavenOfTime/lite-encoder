//! Picture order count and display order, spec 8.3.1.
//!
//! IRAP pictures are types 16 to 23. `NoRaslOutputFlag` is 1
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

/// `PicOrderCntMsb` of a picture that is not an IRAP picture with
/// NoRaslOutputFlag 1 (spec 8.3.1, equation 8-1): the previous temporal
/// id 0 picture's MSB, moved by one `MaxPicOrderCntLsb` when the LSB wrapped
/// by half the range or more.
pub fn pic_order_cnt_msb(lsb: i64, prev_lsb: i64, prev_msb: i64, max_lsb: i64) -> i64 {
    if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
        prev_msb + max_lsb
    } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
        prev_msb - max_lsb
    } else {
        prev_msb
    }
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
            pic_order_cnt_msb(lsb, prev_lsb, prev_msb, max_lsb)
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

/// What the output process needs to know about one picture besides its
/// order count (spec C.5.2).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutputInfo {
    /// `no_output_of_prior_pics_flag` of the picture's slice header.
    pub no_output_of_prior_pics_flag: bool,
    /// `sps_max_dec_pic_buffering_minus1 + 1` at `HighestTid`.
    pub max_dec_pic_buffering: u32,
    /// `sps_max_num_reorder_pics` at `HighestTid`.
    pub max_num_reorder_pics: u32,
    /// The picture's short-term reference picture set as order count
    /// differences, current and following entries alike.
    pub short_term_deltas: Vec<i64>,
    /// The picture's long-term entries.
    pub long_term: Vec<LongTermEntry>,
}

/// One long-term entry of [`OutputInfo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LongTermEntry {
    /// `PocLsbLt`.
    pub lsb: i64,
    /// `DeltaPocMsbCycleLt` when `delta_poc_msb_present_flag` is 1.
    pub msb_cycle: Option<i64>,
}

/// One decoded picture as the output process sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputPicture {
    pub nal_unit_type: u8,
    /// `PicOrderCntVal`.
    pub order_count: i64,
    /// `MaxPicOrderCntLsb`.
    pub max_order_count_lsb: i64,
    pub no_rasl_output_flag: bool,
    /// `PicOutputFlag`: whether the picture is to be output at all.
    pub output: bool,
}

/// One picture held by the output process.
#[derive(Debug)]
struct Held<T> {
    /// The caller's picture while it still has to be output.
    waiting: Option<T>,
    order_count: i64,
    reference: bool,
    long_term: bool,
}

/// The pictures that left the output process when one more arrived.
#[derive(Debug, PartialEq, Eq)]
pub struct Released<T> {
    /// Pictures to show now, in display order.
    pub output: Vec<T>,
    /// Pictures that were waiting and are never shown.
    pub dropped: Vec<T>,
}

/// The output process of the decoded picture buffer (spec C.5.2, "output
/// order DPB operation"), one picture at a time in decoding order.
///
/// A picture waits until the "bumping" process (C.5.2.4) outputs it: while
/// more pictures wait than `sps_max_num_reorder_pics` allows, or while the
/// buffer, marked by each picture's reference picture set, is full.
///
/// Pictures still waiting are dropped when an IRAP picture with
/// NoRaslOutputFlag 1 (not the first picture) has NoOutputOfPriorPicsFlag 1:
/// always for a CRA picture, otherwise as its `no_output_of_prior_pics_flag`
/// says (C.5.2.2).
///
/// The `SpsMaxLatencyPictures` condition is left out. It can only make a
/// picture come out sooner, never in another order.
#[derive(Debug)]
pub struct OutputProcess<T> {
    held: Vec<Held<T>>,
}

impl<T> Default for OutputProcess<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> OutputProcess<T> {
    pub fn new() -> Self {
        OutputProcess { held: Vec::new() }
    }

    /// Pictures in the buffer: waiting for output, kept for reference, or
    /// both.
    pub fn held(&self) -> usize {
        self.held.len()
    }

    /// Pictures waiting for output.
    pub fn waiting(&self) -> usize {
        self.held.iter().filter(|entry| entry.waiting.is_some()).count()
    }

    /// Take the next decoded picture. A RASL picture that is not decoded
    /// must not be passed in: it is never stored.
    pub fn push(&mut self, picture: OutputPicture, info: &OutputInfo, item: T) -> Released<T> {
        let mut released = Released {
            output: Vec::new(),
            dropped: Vec::new(),
        };
        let reorder = info.max_num_reorder_pics as usize;
        let capacity = info.max_dec_pic_buffering as usize;
        let kind = picture.nal_unit_type;
        if is_irap(kind) && picture.no_rasl_output_flag {
            if is_cra(kind) || info.no_output_of_prior_pics_flag {
                released.dropped.extend(self.held.drain(..).filter_map(|entry| entry.waiting));
            } else {
                released.output = self.flush();
            }
        } else {
            self.mark_references(&picture, info);
            self.held.retain(|entry| entry.waiting.is_some() || entry.reference);
            while self.waiting() > reorder || self.held.len() >= capacity {
                let Some(item) = self.bump() else { break };
                released.output.push(item);
            }
        }
        self.held.push(Held {
            waiting: picture.output.then_some(item),
            order_count: picture.order_count,
            reference: true,
            long_term: false,
        });
        while self.waiting() > reorder {
            let Some(item) = self.bump() else { break };
            released.output.push(item);
        }
        released
    }

    /// Empty the buffer at the end of the stream: every picture still
    /// waiting, in display order.
    pub fn flush(&mut self) -> Vec<T> {
        let mut output = Vec::new();
        while let Some(item) = self.bump() {
            output.push(item);
        }
        self.held.clear();
        output
    }

    /// Mark the held pictures by the current picture's reference picture
    /// set (spec 8.3.2).
    fn mark_references(&mut self, picture: &OutputPicture, info: &OutputInfo) {
        let order_count = picture.order_count;
        let max_lsb = picture.max_order_count_lsb;
        for entry in self.held.iter_mut() {
            entry.reference = false;
        }
        for lt in &info.long_term {
            let found = self.held.iter_mut().find(|entry| match lt.msb_cycle {
                Some(cycle) => {
                    entry.order_count
                        == lt.lsb + order_count - cycle * max_lsb - (order_count & (max_lsb - 1))
                }
                None => entry.order_count & (max_lsb - 1) == lt.lsb,
            });
            if let Some(entry) = found {
                entry.reference = true;
                entry.long_term = true;
            }
        }
        for &delta in &info.short_term_deltas {
            let target = order_count + delta;
            if let Some(entry) = self
                .held
                .iter_mut()
                .find(|entry| !entry.long_term && entry.order_count == target)
            {
                entry.reference = true;
            }
        }
    }

    /// The "bumping" process (spec C.5.2.4): the waiting picture with the
    /// smallest order count is output, and its buffer emptied when it is no
    /// longer a reference. Returns `None` when no picture waits.
    fn bump(&mut self) -> Option<T> {
        let position = self
            .held
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.waiting.is_some())
            .min_by_key(|(_, entry)| entry.order_count)
            .map(|(position, _)| position)?;
        let item = self.held[position].waiting.take();
        if !self.held[position].reference {
            self.held.remove(position);
        }
        item
    }
}

/// Run the output process over a whole stream's pictures in decoding order
/// and clear `output` on every picture that is dropped without being output
/// (see [`OutputProcess`]). Output positions do not change; only output
/// flags do.
pub fn apply_output_process(
    pictures: &[Picture],
    placements: &mut [Placement],
    infos: &[OutputInfo],
) {
    let mut process = OutputProcess::new();
    let mut rasl_not_output = false;
    for (index, picture) in pictures.iter().enumerate() {
        let (Some(placement), Some(info)) = (placements.get(index), infos.get(index)) else {
            break;
        };
        let kind = picture.nal_unit_type;
        if is_irap(kind) {
            rasl_not_output = placement.no_rasl_output_flag;
        }
        if is_rasl(kind) && rasl_not_output {
            // Not decoded, so never stored.
            continue;
        }
        let step = OutputPicture {
            nal_unit_type: kind,
            order_count: placement.order_count,
            max_order_count_lsb: 1i64
                << (u32::from(picture.log2_max_pic_order_cnt_lsb_minus4) + 4),
            no_rasl_output_flag: placement.no_rasl_output_flag,
            output: placement.output,
        };
        for dropped in process.push(step, info, index).dropped {
            placements[dropped].output = false;
        }
    }
}
