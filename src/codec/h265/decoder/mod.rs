//! H.265 picture decoder: I, P and B pictures of 8 to 16 bits with any chroma
//! format, and all tools of version 1 and the format range extensions.
//!
//! [`PictureDecoder`] takes whole access units (their NAL units in order,
//! without start codes or length prefixes) and returns the decoded picture of
//! each that holds one, in decoding order. It derives each picture's order
//! count (spec 8.3.1), applies its reference picture set to the pictures it
//! keeps (8.3.2, 8.3.3) and builds each slice's reference picture lists
//! (8.3.4). None of that needs a single sample, so it is done on the caller's
//! thread, in decoding order. What is left is a [`job::PictureJob`], which
//! decodes the slice data (7.3.8, 8.4 to 8.7) and can run on another thread
//! while the next access unit is looked at. See
//! [`crate::codec::frame_threads`].
//!
//! Samples are kept in the fastest type that will do, see [`sample`]: which one
//! is settled once for each picture, in [`PictureDecoder::plan`], and everything
//! from there on is compiled for each of them.
//!
//! The tools for screen content (A.3.7) and colour planes that are coded apart
//! are refused with `Error::Decode`.

mod availability;
mod coding_unit;
mod contexts;
pub mod dpb;
mod edges;
pub mod filter_map;
mod inter;
mod inter_syntax;
pub mod intra;
mod intra_mode;
mod job;
mod kept;
pub mod loop_filter;
mod modification;
mod motion;
pub mod motion_data;
#[cfg(test)]
mod noise;
mod picture;
pub(super) mod reference;
mod residual;
pub mod sample;
mod scaling;
mod scan;
mod slice_data;
#[cfg(test)]
mod slice_writer;
#[cfg(test)]
mod stream_writer;
mod strips;
mod tiles;
pub mod transform;
pub(crate) mod unit;
mod window;

use std::collections::VecDeque;
use std::sync::Arc;

use crate::codec::ffv1::{Form, Planar};
use crate::codec::frame_threads::{thread_count, Task, Workers};
use crate::codec::h264::wide::output::Wanted;
use crate::codec::h265::info::is_rgb;
use crate::codec::h265::nal::{is_bla, is_cra, is_idr, is_irap, is_radl, is_rasl, is_slnr};
use crate::codec::h265::params::{ParameterSets, Pps, Sps};
use crate::codec::h265::poc::{pic_order_cnt_msb, OutputInfo};
use crate::codec::h265::slice::{SliceHeader, SLICE_B, SLICE_I, SLICE_P};
use crate::codec::jpeg::YuvKind;
use crate::media::{DeepFrame, Frame};
use crate::Error;

use super::annexb;
use job::PictureJob;
use kept::{Buffers, Dpb, Kind, Shown, Stored};
use picture::Output;
use reference::{BandLayout, RefPicture};
use sample::{Full, Sample, Wide};
use slice_data::Settings;
use unit::{CodedPicture, Unit};
use window::{Crop, FrameWriter};

/// A decoded and cropped picture. `F` is [`Frame`] for 4:2:0 with 8 bits,
/// [`DeepFrame`] for 4:2:0 with more, and [`Planar`] for anything else.
#[derive(Debug)]
pub struct DecodedPicture<F = Frame> {
    /// Cropped to the conformance window; strides equal to the plane widths; `pts` zero; `concealed_macroblocks` zero.
    pub frame: F,
    pub nal_unit_type: u8,
    /// The slice header's `pic_output_flag` (true when absent).
    pub pic_output_flag: bool,
    /// `PicOrderCntVal` (spec 8.3.1): output order within the coded video
    /// sequence.
    pub pic_order_cnt: i32,
    /// `MaxPicOrderCntLsb` of the picture's SPS.
    pub max_pic_order_cnt_lsb: i32,
    /// `NoRaslOutputFlag`: an IRAP picture that starts a coded video
    /// sequence.
    pub no_rasl_output_flag: bool,
    /// What the output process (spec C.5.2) needs besides.
    pub output_info: OutputInfo,
}

impl<F> DecodedPicture<F> {
    /// The same picture with its samples in another form.
    pub fn map<G>(self, change: impl FnOnce(F) -> G) -> DecodedPicture<G> {
        DecodedPicture {
            frame: change(self.frame),
            nal_unit_type: self.nal_unit_type,
            pic_output_flag: self.pic_output_flag,
            pic_order_cnt: self.pic_order_cnt,
            max_pic_order_cnt_lsb: self.max_pic_order_cnt_lsb,
            no_rasl_output_flag: self.no_rasl_output_flag,
            output_info: self.output_info,
        }
    }
}

/// What one access unit produced.
#[derive(Debug)]
pub enum Outcome {
    /// No picture in this access unit (parameter sets or SEI only).
    NoPicture,
    /// A RASL picture of an IRAP picture with NoRaslOutputFlag 1: not
    /// decoded, never output.
    SkippedRasl,
    /// A 4:2:0 picture with 8 bits a sample.
    Picture(Box<DecodedPicture>),
    /// A 4:2:0 picture with more than 8 bits a sample, in luma or in chroma.
    DeepPicture(Box<DecodedPicture<DeepFrame>>),
    /// A picture without chroma or with more of it than 4:2:0 has, in 4:2:2,
    /// 4:4:4 or RGB. [`PictureDecoder::set_form`] asks for one of the others
    /// instead.
    PlanarPicture(Box<DecodedPicture<Planar>>),
}

/// Decodes one H.265 elementary stream.
///
/// With [`Self::decode`] each access unit gives its outcome before the next
/// one is looked at. To decode several at once, make the decoder with
/// [`Self::with_threads`], hand them in with [`Self::start`], and collect the
/// same outcomes in the same order with [`Self::take_finished`] and
/// [`Self::wait`].
pub struct PictureDecoder {
    sets: ParameterSets,
    sequence: Sequence,
    /// Whether to run the loop filters.
    loop_filters: bool,
    /// Parse the syntax only: no sample is predicted, reconstructed or
    /// filtered.
    parse_only: bool,
    /// What becomes of pictures that are not 4:2:0.
    wanted: Wanted,
    buffers: Buffers,
    /// Access units being decoded, oldest first.
    ///
    /// Before `workers`, so that dropping the decoder cancels the jobs first
    /// and then only waits for threads that are about to end.
    in_flight: VecDeque<InFlight>,
    workers: Workers,
    /// Outcomes that were not asked for yet.
    finished: VecDeque<Result<Outcome, Error>>,
    /// Test hook: the job of the picture with this order count panics near its
    /// end.
    #[cfg(test)]
    panicking_poc: Option<i32>,
}

/// What earlier pictures leave behind for the ones after them.
struct Sequence {
    /// No picture has been decoded yet.
    first_picture: bool,
    /// An end of sequence NAL unit appeared in an earlier access unit.
    eos_pending: bool,
    /// The NoRaslOutputFlag of the most recent IRAP picture.
    rasl_not_output: bool,
    /// Reference pictures kept for later pictures (spec 8.3.2).
    dpb: Dpb,
    /// `PicOrderCntVal` of the previous picture with TemporalId 0 that is
    /// not a RASL, RADL or sub-layer non-reference picture.
    prev_tid0_poc: i64,
}

/// An access unit that was handed in and has not given its outcome yet.
enum InFlight {
    /// It could not be read.
    Unreadable(Error),
    /// The unit is kept in case it has to be planned again.
    Read { unit: Unit, plan: Result<Plan, Error> },
}

enum Plan {
    /// Nothing has to be decoded for this outcome.
    Done(Outcome),
    Decode(Box<Planned>),
}

/// A picture that was handed to the workers.
struct Planned {
    task: Task<Outcome>,
    /// The state to go on from if the job fails: that before the picture.
    /// `None` if it was certain to fail from the start; then the pictures after
    /// it were planned for that.
    after_failure: Option<Sequence>,
    poc: i32,
    /// Order counts of the reference pictures that are missing.
    generated: Vec<i32>,
}

impl InFlight {
    /// Whether the outcome is there.
    fn is_done(&mut self) -> bool {
        match self {
            InFlight::Read { plan: Ok(Plan::Decode(planned)), .. } => planned.task.is_done(),
            _ => true,
        }
    }
}

impl Default for PictureDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PictureDecoder {
    /// A decoder that uses only the caller's thread.
    pub fn new() -> Self {
        Self::with_threads(1)
    }

    /// A decoder that works on up to `threads` pictures at once, each on a
    /// thread of its own. 1 is the same as [`Self::new`].
    ///
    /// 0 means as many as keep every available processor busy.
    pub fn with_threads(threads: usize) -> Self {
        PictureDecoder {
            sets: ParameterSets::new(),
            sequence: Sequence {
                first_picture: true,
                eos_pending: false,
                rasl_not_output: false,
                dpb: Dpb::Eight(Vec::new()),
                prev_tid0_poc: 0,
            },
            loop_filters: true,
            parse_only: false,
            wanted: Wanted { form: Form::Whole, ..Wanted::default() },
            buffers: Buffers::default(),
            in_flight: VecDeque::new(),
            workers: Workers::new(thread_count(threads)),
            finished: VecDeque::new(),
            #[cfg(test)]
            panicking_poc: None,
        }
    }

    /// Parse every syntax element but reconstruct no samples. The pictures
    /// returned are not the decoded pictures; this is for checking the
    /// parser alone.
    pub fn set_parse_only(&mut self, on: bool) {
        self.parse_only = on;
    }

    /// Turns the loop filters (deblocking and SAO) off, to check what comes
    /// before them.
    pub fn set_loop_filters(&mut self, on: bool) {
        self.loop_filters = on;
    }

    /// What to make of pictures that are not 4:2:0, and of RGB which YUV. As
    /// long as this is not called they come out whole.
    ///
    /// It is done on the thread that decodes the picture.
    pub fn set_form(&mut self, form: Form, rgb: YuvKind) {
        self.wanted = Wanted { form, rgb };
    }

    /// Decode one access unit: its NAL units in order, each without start
    /// code or length prefix. Not to be mixed with [`Self::start`].
    pub fn decode(&mut self, nal_units: &[&[u8]]) -> Result<Outcome, Error> {
        self.start(nal_units);
        self.wait().unwrap_or(Ok(Outcome::NoPicture))
    }

    /// Hands in one access unit. Waits first if as many are being decoded as
    /// there are threads, which bounds the memory.
    ///
    /// Each access unit gives one outcome, an error included. After an error
    /// decoding goes on with the next one, as if the one that failed had not
    /// been there.
    pub fn start(&mut self, nal_units: &[&[u8]]) {
        let unit = Unit::read(nal_units, &mut self.sets);
        while self.in_flight.len() >= self.workers.at_once() {
            self.finish_oldest();
        }
        match unit {
            Ok(unit) => self.start_unit(unit),
            Err(error) => self.in_flight.push_back(InFlight::Unreadable(error)),
        }
    }

    /// The outcome of the oldest access unit that has not given one, if it is
    /// there already.
    pub fn take_finished(&mut self) -> Option<Result<Outcome, Error>> {
        while self.in_flight.front_mut().is_some_and(InFlight::is_done) {
            self.finish_oldest();
        }
        self.finished.pop_front()
    }

    /// The same, but waits for it. `None` once every access unit has given its
    /// outcome.
    pub fn wait(&mut self) -> Option<Result<Outcome, Error>> {
        if self.finished.is_empty() {
            self.finish_oldest();
        }
        self.finished.pop_front()
    }

    fn start_unit(&mut self, unit: Unit) {
        let plan = self.plan(&unit);
        self.in_flight.push_back(InFlight::Read { unit, plan });
    }

    /// Works out everything about an access unit that depends on earlier ones,
    /// and hands its picture to the workers.
    fn plan(&mut self, unit: &Unit) -> Result<Plan, Error> {
        let Some(coded) = &unit.picture else {
            self.sequence.eos_pending |= unit.ends_sequence;
            return Ok(Plan::Done(Outcome::NoPicture));
        };
        let mut kind = Kind::of(&coded.sps, &coded.settings);
        if !self.starts_sequence(coded.nal_unit_type) {
            // One picture may do without the tools that the sequence is for.
            kind = kind.max(self.sequence.dpb.kind().filter(|&before| before >= Kind::Wide).unwrap_or(kind));
        }
        match kind {
            Kind::Eight => self.plan_picture::<u8>(coded, unit.ends_sequence),
            Kind::Deep => self.plan_picture::<u16>(coded, unit.ends_sequence),
            Kind::Wide => self.plan_picture::<Wide>(coded, unit.ends_sequence),
            Kind::Full => self.plan_picture::<Full>(coded, unit.ends_sequence),
        }
    }

    /// Whether a picture of this NAL unit type is an IRAP picture with
    /// NoRaslOutputFlag 1, which nothing before it matters to.
    fn starts_sequence(&self, kind: u8) -> bool {
        is_idr(kind)
            || is_bla(kind)
            || (is_cra(kind) && (self.sequence.first_picture || self.sequence.eos_pending))
    }

    /// The same for a picture whose samples are kept as `S`.
    fn plan_picture<S: Stored>(&mut self, coded: &Arc<CodedPicture>, ends_sequence: bool) -> Result<Plan, Error> {
        let CodedPicture { sps, pps, settings, .. } = &**coded;
        let kind = coded.nal_unit_type;
        let irap = is_irap(kind);
        let no_rasl_output = self.starts_sequence(kind);

        if is_rasl(kind) && self.sequence.rasl_not_output {
            self.sequence.first_picture = false;
            self.sequence.eos_pending = ends_sequence;
            return Ok(Plan::Done(Outcome::SkippedRasl));
        }

        // Picture order count (spec 8.3.1).
        let first = coded.first();
        let max_lsb = 1i64 << (u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4);
        let lsb = i64::from(first.slice_pic_order_cnt_lsb);
        let msb = if irap && no_rasl_output {
            0
        } else {
            let prev_lsb = self.sequence.prev_tid0_poc & (max_lsb - 1);
            let prev_msb = self.sequence.prev_tid0_poc - prev_lsb;
            pic_order_cnt_msb(lsb, prev_lsb, prev_msb, max_lsb)
        };
        let poc = i32::try_from(msb + lsb)
            .map_err(|_| Error::Decode("H.265 picture order count is out of range".into()))?;
        let temporal_id = first.nal_unit_header.nuh_temporal_id_plus1.saturating_sub(1);
        let updates_prev_tid0 = temporal_id == 0 && !is_rasl(kind) && !is_radl(kind) && !is_slnr(kind);

        // Reference picture set (spec 8.3.2). The buffer it leaves replaces the
        // one before only if the picture decodes.
        let format = settings.format;
        let rps = dpb::RpsPocs::from_header(first, sps, poc, is_idr(kind))?;
        let previous: &[dpb::DpbEntry<S>] = if irap && no_rasl_output {
            &[]
        } else {
            S::entries(&self.sequence.dpb).ok_or_else(|| {
                Error::Decode(format!("H.265 picture is {format}, or uses other tools, unlike those before it"))
            })?
        };
        let layout = Arc::new(BandLayout::new(format, settings.log2_ctb, &settings.tiles.row_ends));
        if self.buffers.format != format {
            // Those still in use go when their pictures do.
            self.buffers = Buffers::for_format(format);
        }
        let pool = S::pool(&self.buffers);
        let generate = |poc| RefPicture::generated(poc, Arc::clone(&layout), &pool.bands);
        let applied = dpb::apply_rps(previous, &rps, max_lsb as i32, format, generate)?;

        let mut inter = Vec::with_capacity(coded.segments.len());
        let mut broken = None;
        for segment in &coded.segments {
            match inter_slice(&segment.header, pps, settings, &applied.refs, poc, irap) {
                Ok(slice) => inter.push(slice),
                Err(error) => {
                    broken = Some(error);
                    break;
                }
            }
        }

        let (picture, writer) = RefPicture::new(poc, Arc::clone(&layout), &pool.bands);
        let after_failure = broken.is_none().then(|| {
            // The decoded picture joins the buffer as a short-term reference.
            let mut entries = applied.entries;
            entries.push(dpb::DpbEntry { pic: Arc::new(picture), long_term: false });
            let before = &self.sequence;
            let after = Sequence {
                first_picture: false,
                eos_pending: ends_sequence,
                rasl_not_output: if irap { no_rasl_output } else { before.rasl_not_output },
                dpb: S::dpb(entries),
                prev_tid0_poc: if updates_prev_tid0 { i64::from(poc) } else { before.prev_tid0_poc },
            };
            std::mem::replace(&mut self.sequence, after)
        });

        let job = PictureJob {
            coded: Arc::clone(coded),
            poc,
            inter,
            broken,
            output: Output { layout, writer, frame: FrameWriter::new(crop_of(sps), format.chroma), index: 0 },
            filtered: self.loop_filters && !self.parse_only,
            reconstruct: !self.parse_only,
            #[cfg(test)]
            panics: self.panicking_poc == Some(poc),
        };
        let pic_output_flag = first.pic_output_flag != 0;
        let output_info = annexb::output_info(first, sps);
        let memories = Arc::clone(&pool.memories);
        let shown = Shown { format, rgb: is_rgb(sps), wanted: self.wanted };
        let task = self.workers.run(move |stop| {
            let mut memory = memories.take().unwrap_or_default();
            let frame = job.run(&mut memory, stop);
            memories.put(memory);
            let picture = DecodedPicture {
                frame: frame?,
                nal_unit_type: kind,
                pic_output_flag,
                pic_order_cnt: poc,
                max_pic_order_cnt_lsb: max_lsb as i32,
                no_rasl_output_flag: irap && no_rasl_output,
                output_info,
            };
            Ok(S::outcome(picture, &shown))
        });
        Ok(Plan::Decode(Box::new(Planned { task, after_failure, poc, generated: applied.generated })))
    }

    /// Waits for the oldest access unit in flight and puts its outcome into
    /// `finished`.
    fn finish_oldest(&mut self) {
        let planned = match self.in_flight.pop_front() {
            None => return,
            Some(InFlight::Read { plan: Ok(Plan::Decode(planned)), .. }) => *planned,
            Some(InFlight::Read { plan: Ok(Plan::Done(outcome)), .. }) => {
                self.finished.push_back(Ok(outcome));
                return;
            }
            Some(InFlight::Read { plan: Err(error), .. } | InFlight::Unreadable(error)) => {
                self.finished.push_back(Err(error));
                return;
            }
        };
        let Planned { task, after_failure, poc, generated } = planned;
        // Not before, since a picture may be planned more than once.
        if !generated.is_empty() {
            tracing::warn!(
                "H.265 picture {poc} names reference pictures that are missing: {generated:?}; using grey pictures in their place"
            );
        }
        let outcome = task.wait();
        let failed = outcome.is_err();
        self.finished.push_back(outcome);
        if let (true, Some(sequence)) = (failed, after_failure) {
            self.plan_again(sequence);
        }
    }

    /// Plans everything in flight again, after the picture before it failed and
    /// left `sequence` behind.
    ///
    /// By the time a job fails, the pictures after it have been planned as if
    /// it had not. This is rare, and it keeps the output the same for any
    /// number of threads.
    fn plan_again(&mut self, sequence: Sequence) {
        self.sequence = sequence;
        let later = std::mem::take(&mut self.in_flight);
        for unit in &later {
            if let InFlight::Read { plan: Ok(Plan::Decode(planned)), .. } = unit {
                planned.task.cancel();
            }
        }
        // All of them end before the first new one starts, so there are never
        // more pictures in memory than threads.
        let later: Vec<_> = later
            .into_iter()
            .map(|unit| match unit {
                InFlight::Unreadable(error) => Err(error),
                InFlight::Read { unit, plan } => {
                    if let Ok(Plan::Decode(planned)) = plan {
                        let _ = planned.task.wait();
                    }
                    Ok(unit)
                }
            })
            .collect();
        for unit in later {
            match unit {
                Ok(unit) => self.start_unit(unit),
                Err(error) => self.in_flight.push_back(InFlight::Unreadable(error)),
            }
        }
    }
}

/// The conformance window of an SPS (7.4.3.2.1).
fn crop_of(sps: &Sps) -> Crop {
    let (width, height) = sps.cropped_size();
    Crop {
        // The offsets are in units of chroma samples.
        left: sps.sub_width_c() as usize * usize::from(sps.conf_win_left_offset),
        top: sps.sub_height_c() as usize * usize::from(sps.conf_win_top_offset),
        width: width as usize,
        height: height as usize,
    }
}

/// The inter prediction settings of one slice segment: its reference
/// picture lists (spec 8.3.4), merge settings, collocated picture and
/// weights.
fn inter_slice<S: Sample>(
    sh: &SliceHeader,
    pps: &Pps,
    settings: &Settings,
    refs: &dpb::CurrentRefs<S>,
    poc: i32,
    irap: bool,
) -> Result<motion::InterSlice<S>, Error> {
    if ![SLICE_I, SLICE_P, SLICE_B].contains(&sh.slice_type) {
        return Err(Error::Decode(format!("H.265 slice_type {} is not a known slice type", sh.slice_type)));
    }
    if irap && sh.slice_type != SLICE_I {
        return Err(Error::Decode("H.265 IRAP picture has a P or B slice".into()));
    }
    let lists = dpb::ref_pic_lists(sh, refs)?;
    if sh.slice_type == SLICE_I {
        return Ok(motion::InterSlice {
            slice_type: sh.slice_type,
            lists,
            ..motion::InterSlice::default()
        });
    }
    let temporal_mvp = sh.slice_temporal_mvp_enabled_flag != 0;
    let collocated_from_l0 = sh.slice_type != SLICE_B || sh.collocated_from_l0_flag != 0;
    let col_pic = if temporal_mvp {
        let list = if collocated_from_l0 { 0 } else { 1 };
        let entry = lists[list]
            .get(usize::from(sh.collocated_ref_idx))
            .ok_or_else(|| {
                Error::Decode("H.265 collocated_ref_idx is outside its list".into())
            })?;
        Some(entry.pic.clone())
    } else {
        None
    };
    let no_backward_pred = lists.iter().flatten().all(|entry| entry.poc <= poc);
    let weighted = (sh.slice_type == SLICE_P && pps.weighted_pred_flag != 0)
        || (sh.slice_type == SLICE_B && pps.weighted_bipred_flag != 0);
    let weights = if weighted {
        let precise_chroma = settings.tools.precise_offsets.then_some(settings.format.bit_depths[1]);
        Some(inter::PredWeights::from_header(sh, precise_chroma)?)
    } else {
        None
    };
    let five_minus = usize::from(sh.five_minus_max_num_merge_cand).min(4);
    Ok(motion::InterSlice {
        slice_type: sh.slice_type,
        lists,
        max_num_merge_cand: 5 - five_minus,
        log2_par_mrg_level: u32::from(pps.log2_parallel_merge_level_minus2) + 2,
        temporal_mvp,
        col_pic,
        collocated_from_l0,
        no_backward_pred,
        weights,
    })
}

/// Re-export so callers can list access units with part 1's splitter.
pub use annexb::access_units;

#[cfg(test)]
mod tests {
    use super::job::JobMemory;
    use super::reference::tests::eight;
    use super::reference::Chroma;
    use super::*;

    fn refs() -> dpb::CurrentRefs<u8> {
        let entry = |poc: i32| dpb::RefEntry {
            pic: Arc::new(RefPicture::generated(
                poc,
                Arc::new(BandLayout::new(eight(16, 16), 4, &[1])),
                &Arc::default(),
            )),
            poc,
            long_term: false,
        };
        dpb::CurrentRefs {
            st_curr_before: vec![entry(4)],
            st_curr_after: vec![entry(12)],
            lt_curr: Vec::new(),
        }
    }

    #[test]
    fn slice_settings_come_from_the_header_and_pps() {
        let pps = Pps {
            log2_parallel_merge_level_minus2: 2,
            weighted_bipred_flag: 1,
            ..Pps::default()
        };
        let sps = Sps { pic_width_in_luma_samples: 16, pic_height_in_luma_samples: 16, ..Sps::default() };
        let settings = Settings::new(&sps, &pps, tiles::TileLayout::new(&sps, &pps).unwrap());
        let sh = SliceHeader {
            slice_type: SLICE_B,
            five_minus_max_num_merge_cand: 2,
            slice_temporal_mvp_enabled_flag: 1,
            collocated_from_l0_flag: 0,
            ..SliceHeader::default()
        };
        let inter = inter_slice(&sh, &pps, &settings, &refs(), 8, false).unwrap();
        assert_eq!(inter.log2_par_mrg_level, 4);
        assert_eq!(inter.max_num_merge_cand, 3);
        assert!(inter.weights.is_some(), "weighted_bipred_flag applies to B slices");
        assert!(!inter.collocated_from_l0);
        assert_eq!(inter.col_pic.as_ref().map(|pic| pic.poc), Some(12));
        assert!(!inter.no_backward_pred, "picture 12 follows picture 8");
        // weighted_bipred_flag does not apply to P slices.
        let sh = SliceHeader {
            slice_type: SLICE_P,
            ..sh
        };
        let inter = inter_slice(&sh, &pps, &settings, &refs(), 8, false).unwrap();
        assert!(inter.weights.is_none());
        assert!(inter.collocated_from_l0);
    }

    /// One IDR picture, then P and B pictures that predict from each other.
    const CLIP: &[u8] = include_bytes!("../../../../tests/fixtures/x265-hevc-pb-176x144.hevc");

    /// What each access unit gives: a checksum of its picture, or the error in
    /// its place.
    fn outcomes(decoder: &mut PictureDecoder, units: &[Vec<u8>]) -> Vec<Result<u64, String>> {
        let note = |outcome: Result<Outcome, Error>| match outcome {
            Ok(Outcome::Picture(picture)) => {
                let samples = picture.frame.planes.iter().flatten();
                Ok(samples.fold(0u64, |sum, &sample| sum.wrapping_mul(31).wrapping_add(sample.into())))
            }
            Ok(Outcome::DeepPicture(picture)) => {
                let samples = picture.frame.planes.iter().flatten();
                Ok(samples.fold(0u64, |sum, &sample| sum.wrapping_mul(31).wrapping_add(sample.into())))
            }
            Ok(Outcome::PlanarPicture(picture)) => {
                let samples = picture.frame.planes.iter().flatten();
                Ok(samples.fold(0u64, |sum, &sample| sum.wrapping_mul(31).wrapping_add(sample.into())))
            }
            Ok(Outcome::NoPicture | Outcome::SkippedRasl) => Ok(0),
            Err(error) => Err(error.to_string()),
        };
        let mut all = Vec::new();
        for unit in units {
            decoder.start(&annexb::nal_units(unit).collect::<Vec<_>>());
            all.extend(std::iter::from_fn(|| decoder.take_finished()).map(note));
        }
        all.extend(std::iter::from_fn(|| decoder.wait()).map(note));
        all
    }

    /// The same on a thread of its own, since a decoder that hangs would
    /// otherwise hang the test.
    fn outcomes_in_time(mut decoder: PictureDecoder, units: &[Vec<u8>]) -> Vec<Result<u64, String>> {
        let units = units.to_vec();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || sender.send(outcomes(&mut decoder, &units)));
        receiver.recv_timeout(std::time::Duration::from_secs(60)).expect("the decoder hangs")
    }

    /// A bug in the decoder must not hang whoever waits for its picture. It is
    /// an error like any other: the pictures after it are planned without it.
    #[test]
    fn a_panic_in_a_job_is_an_error_in_its_place() {
        let units = annexb::access_units(CLIP);
        let good = outcomes(&mut PictureDecoder::new(), &units);
        // The same clip with a picture that fails in the ordinary way.
        let mut damaged = units.clone();
        let hit = 2;
        let len = damaged[hit].len();
        damaged[hit].truncate(len - 4);
        let mut want = outcomes(&mut PictureDecoder::new(), &damaged);
        assert!(want[hit].is_err());
        assert_eq!(want[..hit], good[..hit]);
        assert_ne!(want[hit + 1..], good[hit + 1..], "nothing predicts from that picture");
        // The rest is what comes out when that picture was never there.
        let without = [&units[..hit], &units[hit + 1..]].concat();
        let without = outcomes(&mut PictureDecoder::new(), &without);
        assert_eq!(without, [&want[..hit], &want[hit + 1..]].concat());
        let poc = {
            let mut decoder = PictureDecoder::new();
            let nals = |unit| annexb::nal_units(unit).collect::<Vec<_>>();
            let mut last = units[..=hit].iter().map(|unit| decoder.decode(&nals(unit)).unwrap());
            match last.nth(hit) {
                Some(Outcome::Picture(picture)) => picture.pic_order_cnt,
                other => panic!("{other:?}"),
            }
        };
        for threads in [2, 3, 8] {
            let mut decoder = PictureDecoder::with_threads(threads);
            decoder.panicking_poc = Some(poc);
            let results = outcomes_in_time(decoder, &units);
            let error = results[hit].as_ref().unwrap_err();
            assert!(error.contains("a test asked for this panic"), "{error}");
            want[hit].clone_from(&results[hit]);
            assert_eq!(results, want, "{threads} threads");
        }
    }

    /// However long the stream, there are never more pictures in the works
    /// than threads, nor more buffers than those and the reference pictures
    /// need.
    #[test]
    fn memory_is_bounded_by_threads_and_reference_pictures() {
        for threads in [1, 2, 5] {
            let mut decoder = PictureDecoder::with_threads(threads);
            for unit in std::iter::repeat_n(annexb::access_units(CLIP), 3).flatten() {
                decoder.start(&annexb::nal_units(&unit).collect::<Vec<_>>());
                assert!(decoder.in_flight.len() <= threads);
                while let Some(outcome) = decoder.take_finished() {
                    outcome.unwrap();
                }
            }
            while let Some(outcome) = decoder.wait() {
                outcome.unwrap();
            }
            let most_refs = <u8 as Stored>::entries(&decoder.sequence.dpb).unwrap().len().max(6);
            let pool = <u8 as Stored>::pool(&decoder.buffers);
            let (bands, memories) = (Arc::clone(&pool.bands), Arc::clone(&pool.memories));
            drop(decoder);
            // Now everything that was ever allocated is back. The clip has
            // three rows of 64x64 coding tree blocks.
            assert!((1..=threads).contains(&memories.len()), "{}", memories.len());
            // Every picture in flight can be one more than the reference
            // pictures, or hold on to one that left the buffer.
            let most = (most_refs + 2 * threads) * 3;
            assert!((3..=most).contains(&bands.len()), "{} of {most}", bands.len());
        }
    }

    /// Jobs that fail or that nobody wants any more leave no rows missing: a
    /// reader gets all of them, blank if need be.
    #[test]
    fn a_failed_picture_is_published_to_its_end() {
        let mut units = annexb::access_units(CLIP);
        let len = units[0].len();
        units[0].truncate(len - 4);
        let mut sets = ParameterSets::new();
        let unit = Unit::read(&annexb::nal_units(&units[0]).collect::<Vec<_>>(), &mut sets).unwrap();
        let coded = unit.picture.expect("a picture");
        let settings = &coded.settings;
        let layout =
            Arc::new(BandLayout::new(settings.format, settings.log2_ctb, &settings.tiles.row_ends));
        let job = |writer| PictureJob {
            coded: Arc::clone(&coded),
            poc: 0,
            inter: vec![motion::InterSlice { slice_type: SLICE_I, ..Default::default() }],
            // An error in the slice segments before it still comes first.
            broken: Some(Error::Decode("of a later slice segment".into())),
            output: Output {
                layout: Arc::clone(&layout),
                writer,
                frame: FrameWriter::new(crop_of(&coded.sps), Chroma::QUARTER),
                index: 0,
            },
            filtered: true,
            reconstruct: true,
            panics: false,
        };
        let mut memory = JobMemory::<u8>::default();
        for stopped in [false, true] {
            let (picture, writer) = RefPicture::new(0, Arc::clone(&layout), &Arc::default());
            let stop = crate::codec::frame_threads::Stop::default();
            if stopped {
                stop.set();
            }
            let error = job(writer).run(&mut memory, &stop).err().expect("an error").to_string();
            assert_eq!(error.contains("cancelled"), stopped, "{error}");
            assert_eq!(error.contains("slice segment data ends"), !stopped, "{error}");
            // The memory is still there, as it is between two pictures.
            assert_eq!(reference::tests::writer_index(&picture), layout.bands.len());
        }
    }
}
