//! H.264 front end: parameter-set lifetime, picture order and hand-off.
//!
//! This owns long-lived SPS/PPS state and turns one Annex B access unit into
//! entropy-coded slices. It then works out everything about their picture that
//! depends on earlier pictures: its place in display order, its reference
//! lists, and what it does to the decoded picture buffer. None of that needs a
//! single sample, so it is done here, in decoding order. What is left is a
//! [`PictureJob`], which can run on another thread while the next access unit
//! is looked at. See [`crate::codec::frame_threads`].
//!
//! # When a picture fails
//!
//! A picture that cannot be decoded gives an error in its place, and the
//! pictures after it start from an empty decoded picture buffer, as if they
//! followed an IDR picture. But by the time a job fails, the pictures after it
//! have been planned as if it had not. So their jobs are cancelled and made
//! again ([`Frontend::replan`]). That is rare, and it keeps the output the
//! same for any number of threads.
//!
//! # Fields
//!
//! A frame of interlaced video can be coded as two pictures, one per field.
//! They are planned and fail together, and come out as one frame, but each is
//! a job of its own: the second one can refer to the first and waits for its
//! rows like for those of any other picture.
//!
//! The first field alone does not say whether there is a second one. If they
//! come in different access units, it has to wait for the next one.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use h264_reader::nal::pps::PicParameterSet;
use h264_reader::nal::sps::SeqParameterSet;
use h264_reader::nal::{Nal, RefNal, UnitType};
use h264_reader::Context;

use crate::codec::ffv1::{AnyPicture, Form, Planar};
use crate::codec::frame_threads::{Stash, Task, Workers};
use crate::codec::jpeg::YuvKind;
use crate::media::{Decoder, Frame, Packet};
use crate::Error;

use super::annexb;
use super::dpb::{Dpb, NewReference, RefMarking};
use super::output::OutputQueue;
use super::picture::{Band, Picture, PictureWriter, Structure};
use super::picture_decode::{PictureJob, SliceReferences, Workspace};
use super::poc::{OrderInfo, Poc, PocState, PocSyntax};
use super::scan::{self, Scan};
use super::slice::{self, PictureConfig, Slice, SliceInfo, SliceKind};
use super::turns::Turns;
use super::wide::output::Wanted;

/// Decodes one H.264 elementary stream.
///
/// [`Self::new`] decodes on the caller's thread and returns pictures as soon
/// as they are ready to be shown. [`Self::with_threads`] decodes several
/// pictures at once and returns the same pictures, only later.
#[derive(Debug, Default)]
pub struct Frontend {
    context: Context,
    /// A field that waits for the other field of its frame.
    waiting: Option<Unit>,
    sequence: Sequence,
    queue: OutputQueue<Shown>,
    buffers: Buffers,
    /// Pictures being decoded, oldest first.
    ///
    /// Before `workers`, so that dropping the decoder cancels the jobs first
    /// and then only waits for threads that are about to end.
    in_flight: VecDeque<InFlight>,
    workers: Workers,
    /// How many of the workers do something at the same time.
    turns: Arc<Turns>,
    /// What came out of finished pictures and was not returned yet.
    ready: VecDeque<Result<Shown, Error>>,
    /// See [`Self::scans`].
    scans: Vec<Scan>,
    /// The form to return pictures in, see [`Self::set_form`].
    wanted: Wanted,
    /// Test hook for exercising an output delay the stream does not declare.
    #[cfg(test)]
    forced_delay: Option<super::output::OutputDelay>,
    /// Test hook: the job of the picture with this id panics near its end.
    #[cfg(test)]
    panicking_id: Option<u32>,
}

/// What earlier pictures leave behind for the ones after them.
#[derive(Debug, Clone, Default)]
struct Sequence {
    /// The configuration of the pictures `dpb` holds. A new coded video
    /// sequence can change it.
    config: Option<PictureConfig>,
    /// `None` at the start and after a picture that failed.
    dpb: Option<Dpb>,
    poc_state: PocState,
    /// `frame_num` of the last reference picture, for gap detection when
    /// the SPS allows gaps.
    last_reference_frame_num: Option<u16>,
    /// The picture order count of the first picture of all, if that was an I
    /// picture that is not an IDR picture. The stream was cut there, and what
    /// was before it is missing: see [`Frontend::plan`].
    late_start: Option<i64>,
    /// The next picture id to hand out. Ids name pictures across buffer
    /// changes, and some error messages: numbering starts again where a failed
    /// picture left it, so the messages do not depend on the threads.
    next_id: u32,
}

/// Buffers of finished pictures, to be used again.
///
/// Those are large — a 1080p picture is about 3 MB, and its motion another
/// 0.7 MB — and allocating them per picture means faulting in fresh pages every
/// frame, which measured as more of the decode time than reconstruction and
/// deblocking combined.
#[derive(Debug, Default)]
struct Buffers {
    bands: Arc<Stash<Band>>,
    workspaces: Arc<Stash<Workspace>>,
    /// Stands for every picture that was left out of the stream.
    missing: Option<Picture>,
}

/// A frame that is ready to be shown.
#[derive(Debug)]
struct Shown {
    picture: AnyPicture,
    scan: Scan,
}

/// The slices of one frame, kept until it is done in case it has to be planned
/// again.
#[derive(Debug)]
struct Unit {
    /// Those of the frame, or of its first field in decoding order.
    first: Arc<Vec<Slice>>,
    /// Those of the second field.
    second: Option<Arc<Vec<Slice>>>,
    pts: Duration,
    /// What the stream says about showing it, see [`scan::pic_struct`].
    pic_struct: Option<u8>,
}

impl Unit {
    /// Whether these are the slices of the other field of its frame. They have
    /// to be from the next picture in the stream.
    fn is_completed_by(&self, slices: &[Slice]) -> bool {
        let (first, second) = (&self.first[0], &slices[0]);
        self.second.is_none()
            && second.info.picture == first.info.picture
            && second.order.completes(&first.order)
    }

    /// The pictures it consists of, in decoding order.
    fn pictures(&self) -> impl Iterator<Item = &Arc<Vec<Slice>>> {
        std::iter::once(&self.first).chain(&self.second)
    }
}

/// An access unit that was handed in and has not given its result yet.
#[derive(Debug)]
enum InFlight {
    /// Its slices could not be read.
    Unreadable(Error),
    Picture {
        unit: Unit,
        /// `None` for a picture that is left out.
        plan: Result<Option<Box<Planned>>, Error>,
    },
}

/// A frame that was handed to the workers.
#[derive(Debug)]
struct Planned {
    /// For the frame, or one for each field of it that there is.
    tasks: Vec<(Structure, Task<AnyPicture>)>,
    /// The form of the frame. That of fields does not matter.
    wanted: Wanted,
    poc: Poc,
    scan: Scan,
    config: PictureConfig,
    /// Whether the decoded picture buffer could be updated afterwards.
    marking: Result<(), Error>,
    /// The state to go on from if the job fails. `None` if it was certain to
    /// fail from the start: the pictures after it were planned for that.
    after_failure: Option<Sequence>,
}

impl InFlight {
    /// Whether the result is there.
    fn is_done(&mut self) -> bool {
        match self {
            Self::Picture { plan: Ok(Some(planned)), .. } => {
                planned.tasks.iter_mut().all(|(_, task)| task.is_done())
            }
            _ => true,
        }
    }

    /// How many jobs it was made into.
    fn jobs(&self) -> usize {
        match self {
            Self::Picture { plan: Ok(Some(planned)), .. } => planned.tasks.len(),
            _ => 1,
        }
    }
}

impl Frontend {
    /// A decoder that uses only the caller's thread. Every picture comes out
    /// of the call that completes it.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that keeps up to `threads` processors busy, each with a
    /// picture of its own. 1 is the same as [`Self::new`], 0 means as many as
    /// there are.
    ///
    /// It starts half as many threads again, and works on as many pictures:
    /// about a third of them are waiting for rows of the pictures they refer
    /// to at any time. No more than `threads` of them work at once.
    ///
    /// The pictures and errors are the same as with one thread and in the same
    /// order, but they may come out of a later call. Call
    /// [`flush`](Decoder::flush) at the end *until it returns no pictures*: an
    /// error in one of the last pictures takes a call of its own.
    pub fn with_threads(threads: usize) -> Self {
        let threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, |count| count.get()),
            threads => threads,
        };
        Self {
            workers: Workers::new(pictures_at_once(threads)),
            turns: Arc::new(Turns::new(threads)),
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(super) fn force_delay(&mut self, delay: super::output::OutputDelay) {
        self.forced_delay = Some(delay);
    }

    /// For each frame that the last call returned, whether it is interlaced
    /// and which field comes first.
    pub fn scans(&self) -> &[Scan] {
        &self.scans
    }

    /// The form of the pictures that [`Self::decode_any`] returns from now on,
    /// [`Form::Eight`] without this. `rgb` is what YUV to make of RGB.
    pub fn set_form(&mut self, form: Form, rgb: YuvKind) {
        self.wanted = Wanted { form, rgb };
    }

    /// Registers parameter sets then returns CABAC payloads from `access_unit`.
    ///
    /// Input must use Annex B start codes. Parameter sets can arrive in this
    /// access unit or an earlier one; `Context` keeps them until replaced by a
    /// newer set with the same ID, as H.264 requires.
    pub fn parse_access_unit(&mut self, access_unit: &[u8]) -> Result<Vec<Slice>, Error> {
        self.parse(access_unit).map(|(slices, _)| slices)
    }

    /// As [`Self::parse_access_unit`], also gives [`scan::pic_struct`].
    fn parse(&mut self, access_unit: &[u8]) -> Result<(Vec<Slice>, Option<u8>), Error> {
        let mut slices: Vec<Slice> = Vec::new();
        let mut messages = Vec::new();
        // Two start codes in a row leave an empty unit between them, which
        // `RefNal` does not accept.
        for bytes in annexb::nal_units(access_unit).filter(|bytes| !bytes.is_empty()) {
            let nal = RefNal::new(bytes, &[], true);
            let kind = nal
                .header()
                .map_err(|e| Error::Decode(format!("invalid NAL header: {e:?}")))?
                .nal_unit_type();
            match kind {
                UnitType::SeqParameterSet => self.put_sps(&nal)?,
                UnitType::PicParameterSet => self.put_pps(&nal)?,
                // What it says can only be read once the first slice has named
                // the parameter sets.
                UnitType::SEI if slices.is_empty() => messages.push(bytes),
                UnitType::SliceLayerWithoutPartitioningNonIdr
                | UnitType::SliceLayerWithoutPartitioningIdr => {
                    slices.push(slice::parse(&self.context, bytes)?);
                }
                // Data partitioning, SVC/MVC, auxiliary/depth pictures, and
                // reserved/unspecified NAL types cannot be ignored: doing so
                // would turn a supported-looking access unit into corrupted
                // output with media silently missing.
                UnitType::SliceDataPartitionALayer
                | UnitType::SliceDataPartitionBLayer
                | UnitType::SliceDataPartitionCLayer
                | UnitType::SeqParameterSetExtension
                | UnitType::PrefixNALUnit
                | UnitType::SubsetSeqParameterSet
                | UnitType::DepthParameterSet
                | UnitType::SliceLayerWithoutPartitioningAux
                | UnitType::SliceExtension
                | UnitType::SliceExtensionViewComponent
                | UnitType::Reserved(_)
                | UnitType::Unspecified(_) => {
                    return Err(Error::Decode(format!(
                        "unsupported H.264 NAL unit type {}",
                        kind.id()
                    )));
                }
                _ => {}
            }
        }
        let sps = slices.first().and_then(|slice| self.context.sps_by_id(slice.sps_id));
        let pic_struct =
            sps.and_then(|sps| messages.iter().find_map(|nal| scan::pic_struct(nal, sps)));
        Ok((slices, pic_struct))
    }

    /// Parses and decodes one complete picture access unit.
    ///
    /// Returns the pictures whose turn it is to be shown. With several threads
    /// some of them only come out of a later call. An error takes the place of
    /// its picture: the pictures before it come out first, and decoding can go
    /// on after it.
    ///
    /// The two fields of a frame can come in one access unit or in two. They
    /// give one frame, at the time of the first one.
    ///
    /// The frames have 8 bits a sample and 4:2:0 chroma whatever the stream
    /// has. [`Self::decode_any`] can return all of it.
    pub fn decode_access_unit(
        &mut self,
        access_unit: &[u8],
        pts: Duration,
    ) -> Result<Vec<Frame>, Error> {
        self.wanted.form = Form::Eight;
        self.decode_any(access_unit, pts).map(frames)
    }

    /// [`Self::decode_access_unit`] for pictures in any form, see
    /// [`Self::set_form`].
    pub fn decode_any(
        &mut self,
        access_unit: &[u8],
        pts: Duration,
    ) -> Result<Vec<AnyPicture>, Error> {
        let pictures = self.parse(access_unit).and_then(|(slices, pic_struct)| {
            let pictures = split_fields(slices);
            pictures.iter().try_for_each(|slices| check_agreement(slices))?;
            Ok((pictures, pic_struct))
        });
        match pictures {
            Ok((pictures, pic_struct)) => {
                for slices in pictures {
                    self.take_picture(Arc::new(slices), pts, pic_struct);
                }
            }
            Err(error) => {
                self.start_waiting();
                self.make_room();
                self.in_flight.push_back(InFlight::Unreadable(error));
            }
        }
        while self.in_flight.front_mut().is_some_and(InFlight::is_done) {
            self.finish_oldest();
        }
        self.take_ready()
    }

    /// Starts to decode a picture, unless it is a field that may be followed by
    /// the other field of its frame.
    fn take_picture(&mut self, slices: Arc<Vec<Slice>>, pts: Duration, pic_struct: Option<u8>) {
        if let Some(mut unit) = self.waiting.take_if(|unit| unit.is_completed_by(&slices)) {
            unit.second = Some(slices);
            self.make_room();
            self.start(unit);
            return;
        }
        self.start_waiting();
        let is_field = slices[0].info.structure != Structure::Frame;
        let unit = Unit { first: slices, second: None, pts, pic_struct };
        if is_field {
            self.waiting = Some(unit);
        } else {
            self.make_room();
            self.start(unit);
        }
    }

    /// Starts to decode a field that was waiting for another one in vain.
    fn start_waiting(&mut self) {
        if let Some(unit) = self.waiting.take() {
            self.make_room();
            self.start(unit);
        }
    }

    /// Waits until there is a worker for another picture. At most one picture
    /// per worker at any time bounds the memory.
    fn make_room(&mut self) {
        while self.in_flight.iter().map(InFlight::jobs).sum::<usize>() >= self.workers.at_once() {
            self.finish_oldest();
        }
    }

    fn start(&mut self, unit: Unit) {
        let plan = self.plan(&unit).map(|planned| planned.map(Box::new));
        self.in_flight.push_back(InFlight::Picture { unit, plan });
    }

    /// Works out everything about a frame that depends on earlier ones, and
    /// hands it to the workers.
    ///
    /// A stream that was cut out of a longer one can start with an I picture
    /// that is not an IDR picture. The pictures shown after it don't need those
    /// before it, but can still tell the decoder to forget them. Pictures that
    /// are decoded after it and shown before it do need them: these are left
    /// out, and `None` is returned.
    fn plan(&mut self, unit: &Unit) -> Result<Option<Planned>, Error> {
        let first = &unit.first[0];
        let config = first.info.picture;
        if self.sequence.config != Some(config) {
            self.sequence = Sequence {
                config: Some(config),
                next_id: self.sequence.next_id,
                ..Sequence::default()
            };
            // The old buffers can have the wrong size. Those still in use go
            // when their pictures do.
            self.buffers = Buffers::default();
        }
        if config.gaps_allowed && !first.info.idr {
            self.fill_gap(first)?;
        }
        let id = self.sequence.next_id;
        self.sequence.next_id = id.wrapping_add(1);

        let mut frame = NewFrame::new(id);
        for slices in unit.pictures() {
            self.plan_picture(slices, unit.pts, &mut frame)?;
            if !frame.can_succeed() {
                break;
            }
        }
        if !frame.can_succeed() {
            self.sequence.dpb = None;
            // The pictures after it are planned for that already.
            frame.after_failure = None;
        }
        if frame.is_left_out {
            return frame.marking.map(|()| None);
        }
        let poc = frame.poc.expect("every unit has a picture");
        let has_fields = first.info.structure != Structure::Frame || first.info.is_in_pairs();
        Ok(Some(Planned {
            scan: Scan::of(has_fields, &poc, unit.pic_struct),
            poc,
            config,
            after_failure: frame.after_failure,
            tasks: frame.tasks,
            wanted: self.wanted,
            marking: frame.marking,
        }))
    }

    /// Plans a whole frame or the next field of it, and adds what comes of it
    /// to `frame`.
    fn plan_picture(
        &mut self,
        slices: &Arc<Vec<Slice>>,
        pts: Duration,
        frame: &mut NewFrame,
    ) -> Result<(), Error> {
        let first = &slices[0];
        let SliceInfo { picture: config, structure, idr, .. } = first.info;
        let mut dpb = self
            .sequence
            .dpb
            .take()
            .unwrap_or_else(|| Dpb::new(config.max_refs, config.max_frame_num));
        let poc = self.sequence.poc_state.next(&first.order);
        // A second field goes with the first one.
        if frame.poc.is_none() {
            if idr {
                self.sequence.late_start = None;
            } else if frame.id == 0 && slices.iter().all(|slice| slice.info.kind == SliceKind::I) {
                self.sequence.late_start = Some(poc.output);
            }
            frame.is_left_out =
                self.sequence.late_start.is_some_and(|start| poc.output < start);
        }
        let late_start = self.sequence.late_start;
        frame.poc = Some(frame.poc.map_or(poc, |before| before.with_second_field(poc)));
        frame.after_failure = Some(self.sequence.clone());

        if idr {
            dpb.clear();
        }
        let mut slice_references = Vec::with_capacity(slices.len());
        let mut broken = None;
        for slice in slices.iter().filter(|_| !frame.is_left_out) {
            match SliceReferences::new(slice, &dpb, &poc) {
                Ok(references) => slice_references.push(references),
                Err(error) => {
                    broken = Some(error);
                    break;
                }
            }
        }
        let references = dpb.pictures();
        let resets = first.order.resets;
        let writer = if matches!(first.marking, RefMarking::None) {
            None
        } else {
            let (picture, writer) = frame.reference(structure, &config, &self.buffers.bands);
            let new = NewReference {
                picture,
                frame_num: first.info.frame_num,
                structure,
                poc: poc.output_fields,
            };
            frame.marking = dpb.mark_reference(new, &first.marking, late_start.is_some());
            writer
        };
        frame.is_sound = broken.is_none();
        if frame.can_succeed() {
            if writer.is_some() {
                self.sequence.last_reference_frame_num =
                    Some(if idr || resets { 0 } else { first.info.frame_num });
            }
            self.sequence.dpb = Some(dpb);
            // From here on the counts start again.
            if resets {
                self.sequence.late_start = None;
            }
        }
        // As a reference, one that is left out is grey. It only keeps its place
        // in the lists.
        if frame.is_left_out {
            return Ok(());
        }

        let job = PictureJob {
            config,
            structure,
            pts,
            slices: Arc::clone(slices),
            slice_references,
            broken,
            references,
            writer,
            wanted: self.wanted,
            #[cfg(test)]
            panics: self.panicking_id == Some(frame.id),
        };
        let workspaces = Arc::clone(&self.buffers.workspaces);
        let turn = self.turns.line_up();
        let task = self.workers.run(move |stop| {
            turn.run(|| {
                let mut workspace = workspaces.take().unwrap_or_default();
                let decoded = job.run(&mut workspace, stop);
                workspaces.put(workspace);
                decoded
            })
        });
        frame.tasks.push((structure, task));
        Ok(())
    }

    /// Fills the places of the frames whose numbers were left out before the
    /// picture `next`, spec 8.2.5.2. A stream does that if its encoder leaves
    /// out pictures nothing refers to, and says so in its parameter set.
    fn fill_gap(&mut self, next: &Slice) -> Result<(), Error> {
        let config = next.info.picture;
        let mut dpb = self
            .sequence
            .dpb
            .take()
            .unwrap_or_else(|| Dpb::new(config.max_refs, config.max_frame_num));
        let last = self.sequence.last_reference_frame_num;
        let missing: Vec<u16> =
            missing_frame_nums(last, next.info.frame_num, config.max_frame_num).collect();
        // The last ones push out any before them.
        let stay = missing.len().saturating_sub(config.max_refs.max(1));
        for &frame_num in &missing[stay..] {
            let mut picture = self
                .buffers
                .missing
                .get_or_insert_with(|| {
                    let (width, height) = (config.width_mbs, config.height_mbs);
                    Picture::of(config.format, width, height, &self.buffers.bands).0
                })
                .clone();
            picture.set_id(self.sequence.next_id);
            self.sequence.next_id = picture.id.wrapping_add(1);
            // Its order count follows from its number, or is not known.
            let poc = match next.order.syntax {
                PocSyntax::Type0 { .. } => None,
                _ => Some(self.sequence.poc_state.next(&OrderInfo::missing(&next.order, frame_num))),
            };
            dpb.add_missing(picture, frame_num, poc.map(|poc| poc.output_fields))?;
            self.sequence.last_reference_frame_num = Some(frame_num);
        }
        self.sequence.dpb = Some(dpb);
        Ok(())
    }

    /// Waits for the oldest picture in flight and puts what comes of it into
    /// `ready`.
    fn finish_oldest(&mut self) {
        let planned = match self.in_flight.pop_front() {
            None | Some(InFlight::Picture { plan: Ok(None), .. }) => return,
            Some(InFlight::Picture { plan: Ok(Some(planned)), .. }) => planned,
            Some(InFlight::Picture { plan: Err(error), .. } | InFlight::Unreadable(error)) => {
                self.ready.push_back(Err(error));
                return;
            }
        };
        let decoded = finish_tasks(planned.tasks, planned.wanted);
        match decoded {
            Ok(picture) => {
                #[cfg(test)]
                let delay = self.forced_delay.unwrap_or(planned.config.delay);
                #[cfg(not(test))]
                let delay = planned.config.delay;
                let frame = Shown { picture, scan: planned.scan };
                let shown = planned
                    .marking
                    .and_then(|()| self.queue.push(frame, planned.poc, delay));
                match shown {
                    Ok(frames) => self.ready.extend(frames.into_iter().map(Ok)),
                    Err(error) => self.ready.push_back(Err(error)),
                }
            }
            Err(error) => {
                self.ready.push_back(Err(error));
                if let Some(sequence) = planned.after_failure {
                    self.replan(sequence);
                }
            }
        }
    }

    /// Plans every picture in flight again, after the one before them failed
    /// and left `sequence` behind.
    fn replan(&mut self, sequence: Sequence) {
        self.sequence = sequence;
        let later = std::mem::take(&mut self.in_flight);
        for unit in &later {
            if let InFlight::Picture { plan: Ok(Some(planned)), .. } = unit {
                planned.tasks.iter().for_each(|(_, task)| task.cancel());
            }
        }
        // All of them end before the first new one starts, so there are never
        // more pictures in memory than workers.
        let later: Vec<_> = later
            .into_iter()
            .map(|unit| match unit {
                InFlight::Unreadable(error) => Err(error),
                InFlight::Picture { unit, plan } => {
                    if let Ok(Some(planned)) = plan {
                        let _ = finish_tasks(planned.tasks, planned.wanted);
                    }
                    Ok(unit)
                }
            })
            .collect();
        for unit in later {
            match unit {
                Ok(unit) => self.start(unit),
                Err(error) => self.in_flight.push_back(InFlight::Unreadable(error)),
            }
        }
    }

    /// Takes the pictures that are ready up to the first error, or that error
    /// if it is next.
    fn take_ready(&mut self) -> Result<Vec<AnyPicture>, Error> {
        let mut pictures = Vec::new();
        self.scans.clear();
        while let Some(next) = self.ready.pop_front() {
            match next {
                Ok(Shown { picture, scan }) => {
                    pictures.push(picture);
                    self.scans.push(scan);
                }
                Err(error) if pictures.is_empty() => return Err(error),
                Err(error) => {
                    self.ready.push_front(Err(error));
                    break;
                }
            }
        }
        Ok(pictures)
    }

    /// Returns every picture that is left, see [`Decoder::flush`]: call it until
    /// it returns none.
    pub fn flush_any(&mut self) -> Result<Vec<AnyPicture>, Error> {
        self.start_waiting();
        while !self.in_flight.is_empty() {
            self.finish_oldest();
        }
        if self.ready.iter().all(Result::is_ok) {
            self.ready.extend(self.queue.flush().into_iter().map(Ok));
        }
        self.take_ready()
    }

    fn put_sps(&mut self, nal: &RefNal<'_>) -> Result<(), Error> {
        let sps = SeqParameterSet::from_bits(nal.rbsp_bits())
            .map_err(|e| Error::Decode(format!("invalid SPS: {e:?}")))?;
        validate_sps(&sps)?;
        self.context.put_seq_param_set(sps);
        Ok(())
    }

    fn put_pps(&mut self, nal: &RefNal<'_>) -> Result<(), Error> {
        let pps = PicParameterSet::from_bits(&self.context, nal.rbsp_bits())
            .map_err(|e| Error::Decode(format!("invalid PPS: {e:?}")))?;
        validate_pps(&pps)?;
        self.context.put_pic_param_set(pps);
        Ok(())
    }
}

impl Decoder for Frontend {
    fn decode(&mut self, pkt: &Packet) -> Result<Vec<Frame>, Error> {
        self.decode_access_unit(&pkt.data, pkt.pts)
    }

    /// Returns every picture that is left. With several threads there can be
    /// errors among the last ones: this then returns the pictures before the
    /// error, the next call the error, and so on. An empty list is the end.
    fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        self.flush_any().map(frames)
    }
}

/// The pictures with 8 bits a sample and 4:2:0 chroma. That is what they are
/// already if nobody has asked for another form.
fn frames(pictures: Vec<AnyPicture>) -> Vec<Frame> {
    let to_frame = |picture| match picture {
        AnyPicture::Eight(frame) => Some(frame),
        AnyPicture::Whole(planar) => Some(planar.to_frame(Wanted::default().rgb)),
        AnyPicture::Deep(_) => None,
    };
    pictures.into_iter().filter_map(to_frame).collect()
}

/// What becomes of a frame while it is planned, one or two pictures of it.
#[derive(Debug)]
struct NewFrame {
    id: u32,
    tasks: Vec<(Structure, Task<AnyPicture>)>,
    /// Its order counts, `None` before the first picture.
    poc: Option<Poc>,
    /// See [`Frontend::plan`].
    is_left_out: bool,
    /// The frame as others refer to it, if they can, and what publishes its
    /// fields if it has two and they are not decoded yet.
    picture: Option<(Picture, [Option<PictureWriter>; 2])>,
    marking: Result<(), Error>,
    /// Whether the last picture has all its references.
    is_sound: bool,
    after_failure: Option<Sequence>,
}

impl NewFrame {
    fn new(id: u32) -> Self {
        Self {
            id,
            tasks: Vec::new(),
            poc: None,
            is_left_out: false,
            picture: None,
            marking: Ok(()),
            is_sound: true,
            after_failure: None,
        }
    }

    fn can_succeed(&self) -> bool {
        self.is_sound && self.marking.is_ok()
    }

    /// The frame as a reference picture, and what publishes the rows of the
    /// part of it that is decoded next.
    fn reference(
        &mut self,
        part: Structure,
        config: &PictureConfig,
        bands: &Arc<Stash<Band>>,
    ) -> (Picture, Option<PictureWriter>) {
        let (width, height) = (config.width_mbs, config.height_mbs);
        let id = self.id;
        let (picture, writers) = self.picture.get_or_insert_with(|| {
            let (mut picture, writers) = if part == Structure::Frame {
                let (picture, writer) = Picture::of(config.format, width, height, bands);
                (picture, [Some(writer), None])
            } else {
                let (picture, writers) = Picture::in_fields(config.format, width, height, bands);
                (picture, writers.map(Some))
            };
            picture.set_id(id);
            (picture, writers)
        });
        (picture.clone(), writers[part.parity()].take())
    }
}

/// How many pictures to work on to keep `threads` processors busy, when some of
/// them wait for others.
fn pictures_at_once(threads: usize) -> usize {
    match threads {
        0 | 1 => 1,
        threads => threads + threads.div_ceil(2),
    }
}

/// Waits for the jobs of a frame, and gives the frame or the first error.
fn finish_tasks(
    tasks: Vec<(Structure, Task<AnyPicture>)>,
    wanted: Wanted,
) -> Result<AnyPicture, Error> {
    let mut parts = Vec::with_capacity(tasks.len());
    let mut failed = None;
    for (part, task) in tasks {
        if failed.is_some() {
            task.cancel();
        }
        match task.wait() {
            Ok(frame) => parts.push((part, frame)),
            Err(error) => failed = failed.or(Some(error)),
        }
    }
    match failed {
        Some(error) => Err(error),
        None => Ok(weave(parts, wanted)),
    }
}

/// Puts the fields of a frame together. If there is only one, its lines are
/// shown twice.
fn weave(mut parts: Vec<(Structure, AnyPicture)>, wanted: Wanted) -> AnyPicture {
    if let [(Structure::Frame, _)] = parts[..] {
        return parts.remove(0).1;
    }
    let field = |parity: usize| {
        let found = parts.iter().find(|(part, _)| part.parity() == parity);
        &found.unwrap_or(&parts[0]).1
    };
    let both = parts.len() == 2;
    match [field(0), field(1)] {
        [AnyPicture::Eight(top), AnyPicture::Eight(bottom)] => AnyPicture::Eight(Frame {
            height: 2 * top.height,
            planes: std::array::from_fn(|plane| {
                weave_lines(&top.planes[plane], &bottom.planes[plane], top.strides[plane])
            }),
            concealed_macroblocks: top.concealed_macroblocks
                + if both { bottom.concealed_macroblocks } else { 0 },
            ..*top
        }),
        [AnyPicture::Whole(top), AnyPicture::Whole(bottom)] => {
            let field_size = (top.width as usize, top.height as usize);
            let width = |plane| top.layout.plane_size(plane, field_size).0;
            wanted.of_planar(Planar {
                height: 2 * top.height,
                planes: (0..top.planes.len())
                    .map(|plane| weave_lines(&top.planes[plane], &bottom.planes[plane], width(plane)))
                    .collect(),
                concealed_macroblocks: top.concealed_macroblocks
                    + if both { bottom.concealed_macroblocks } else { 0 },
                ..*top
            })
        }
        _ => unreachable!("both fields of a frame have the same form"),
    }
}

/// Lines of `width` samples, in turn from both planes.
fn weave_lines<S: Copy>(top: &[S], bottom: &[S], width: usize) -> Vec<S> {
    let mut lines = Vec::with_capacity(top.len() + bottom.len());
    for (top, bottom) in top.chunks_exact(width).zip(bottom.chunks_exact(width)) {
        lines.extend_from_slice(top);
        lines.extend_from_slice(bottom);
    }
    lines
}

/// Takes the slices of an access unit apart where a field ends and the other
/// one begins.
fn split_fields(slices: Vec<Slice>) -> Vec<Vec<Slice>> {
    let mut pictures: Vec<Vec<Slice>> = Vec::new();
    for slice in slices {
        match pictures.last_mut() {
            Some(picture) if picture[0].info.structure == slice.info.structure => {
                picture.push(slice);
            }
            _ => pictures.push(vec![slice]),
        }
    }
    pictures
}

/// Checks that the slices of an access unit say the same where they must.
fn check_agreement(slices: &[Slice]) -> Result<(), Error> {
    let Some(first) = slices.first() else {
        return Ok(());
    };
    let agree = |same: &dyn Fn(&Slice) -> bool| slices.iter().all(same);
    if !agree(&|slice| slice.info.picture == first.info.picture) {
        return Err(Error::Decode(
            "access unit mixes picture configurations".into(),
        ));
    }
    if !agree(&|slice| slice.info.nal_ref_idc == first.info.nal_ref_idc) {
        return Err(Error::Decode("access unit mixes nal_ref_idc values".into()));
    }
    if !agree(&|slice| slice.marking == first.marking) {
        return Err(Error::Decode(
            "access unit mixes dec_ref_pic_marking values".into(),
        ));
    }
    if (first.info.nal_ref_idc == 0) != matches!(first.marking, RefMarking::None) {
        return Err(Error::Decode(
            "nal_ref_idc and dec_ref_pic_marking disagree".into(),
        ));
    }
    if !agree(&|slice| slice.order == first.order) {
        return Err(Error::Decode(
            "access unit mixes picture order information".into(),
        ));
    }
    Ok(())
}

fn validate_sps(sps: &SeqParameterSet) -> Result<(), Error> {
    slice::sample_format(sps)?;
    // The cropping has to leave something to show, 7.4.2.1.1.
    let (width, height) = sps
        .pixel_dimensions()
        .map_err(|e| Error::Decode(format!("invalid SPS: {e:?}")))?;
    if width == 0 || height == 0 {
        return Err(Error::Decode("invalid SPS: cropping leaves no picture".into()));
    }
    Ok(())
}

/// The numbers between the last reference picture and a picture with number
/// `next`, spec 7-24. That can repeat the last number or have the one after it.
fn missing_frame_nums(
    last_reference: Option<u16>,
    next: u16,
    max_frame_num: u32,
) -> impl Iterator<Item = u16> {
    let after = move |frame_num: u16| ((u32::from(frame_num) + 1) % max_frame_num) as u16;
    let first = last_reference.filter(|&last| last != next).map(after);
    std::iter::successors(first, move |&frame_num| Some(after(frame_num)))
        .take_while(move |&frame_num| frame_num != next)
}

fn validate_pps(pps: &PicParameterSet) -> Result<(), Error> {
    if pps.slice_groups.is_some() {
        return Err(Error::Decode("FMO slice groups are unsupported".into()));
    }
    if pps.redundant_pic_cnt_present_flag {
        return Err(Error::Decode(
            "redundant coded pictures are unsupported".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use h264_reader::nal::sps::{ChromaFormat, FrameMbsFlags};

    use super::*;

    const CAMERA_FIXTURE: &[u8] =
        include_bytes!("../../../tests/fixtures/tapo-1080p-cabac-8x8.h264");

    fn camera_parameter_sets() -> (SeqParameterSet, PicParameterSet) {
        let sps_bytes = annexb::nal_units(CAMERA_FIXTURE)
            .find(|nal| nal.first().is_some_and(|header| header & 0x1f == 7))
            .expect("fixture SPS missing");
        let sps_nal = RefNal::new(sps_bytes, &[], true);
        let sps = SeqParameterSet::from_bits(sps_nal.rbsp_bits()).expect("fixture SPS invalid");

        let pps_bytes = annexb::nal_units(CAMERA_FIXTURE)
            .find(|nal| nal.first().is_some_and(|header| header & 0x1f == 8))
            .expect("fixture PPS missing");
        let pps_nal = RefNal::new(pps_bytes, &[], true);
        let mut context = Context::default();
        context.put_seq_param_set(sps.clone());
        let pps =
            PicParameterSet::from_bits(&context, pps_nal.rbsp_bits()).expect("fixture PPS invalid");
        (sps, pps)
    }

    #[test]
    fn metadata_only_access_units_need_no_parameter_sets() {
        let mut frontend = Frontend::new();
        let access_unit = [0, 0, 1, 9, 0xf0, 0, 0, 1, 6, 0x80];
        assert!(frontend.parse_access_unit(&access_unit).unwrap().is_empty());
    }

    #[test]
    fn malformed_nal_header_is_rejected() {
        let mut frontend = Frontend::new();
        let access_unit = [0, 0, 1, 0x80];
        assert!(frontend.parse_access_unit(&access_unit).is_err());
    }

    #[test]
    fn slice_info_preserves_nal_ref_idc() {
        let mut frontend = Frontend::new();
        for access_unit in annexb::access_units(CAMERA_FIXTURE) {
            let expected = annexb::nal_units(access_unit)
                .find(|nal| {
                    nal.first()
                        .is_some_and(|header| header & 0x1f == 1 || header & 0x1f == 5)
                })
                .map(|nal| (nal[0] & 0x60) >> 5);
            let slices = frontend.parse_access_unit(access_unit).unwrap();
            if let Some(expected) = expected {
                assert!(!slices.is_empty());
                assert!(slices
                    .iter()
                    .all(|slice| slice.info.nal_ref_idc == expected));
            }
        }
    }

    #[test]
    fn unsupported_slice_partitions_and_extensions_are_rejected() {
        for nal_type in [2, 3, 4, 13, 14, 15, 16, 19, 20, 21, 22, 24] {
            let mut frontend = Frontend::new();
            let access_unit = [0, 0, 1, nal_type, 0x80];
            let error = frontend.parse_access_unit(&access_unit).unwrap_err();
            assert!(error
                .to_string()
                .contains("unsupported H.264 NAL unit type"));
        }
    }

    #[test]
    fn tapo_fixture_parameter_sets_reject_unsupported_reference_flags() {
        let (mut sps, mut pps) = camera_parameter_sets();
        assert!(!sps.gaps_in_frame_num_value_allowed_flag);
        assert!(!pps.weighted_pred_flag);
        assert!(!pps.redundant_pic_cnt_present_flag);

        sps.gaps_in_frame_num_value_allowed_flag = true;
        assert!(validate_sps(&sps).is_ok());

        pps.weighted_pred_flag = true;
        assert!(validate_pps(&pps).is_ok());

        pps.weighted_pred_flag = false;
        pps.redundant_pic_cnt_present_flag = true;
        assert!(validate_pps(&pps)
            .unwrap_err()
            .to_string()
            .contains("redundant coded pictures"));
    }

    #[test]
    fn a_real_frame_number_gap_is_detected() {
        let missing = |next, last| missing_frame_nums(last, next, 16).collect::<Vec<_>>();
        assert_eq!(missing(5, Some(4)), []);
        assert_eq!(missing(7, Some(4)), [5, 6]);
        // A non-reference picture may repeat the last reference's number.
        assert_eq!(missing(4, Some(4)), []);
        // The increment wraps modulo MaxFrameNum.
        assert_eq!(missing(0, Some(15)), []);
        assert_eq!(missing(1, Some(14)), [15, 0]);
        assert_eq!(missing(3, None), []);
    }

    #[test]
    fn only_unsupported_sps_and_pps_features_are_rejected() {
        let (sps, mut pps) = camera_parameter_sets();

        // Every shape of chroma and every depth up to 14 bits decodes, without
        // loss too; 15 bits are in no profile.
        for chroma in [
            ChromaFormat::Monochrome,
            ChromaFormat::YUV422,
            ChromaFormat::YUV444,
        ] {
            let mut wide = sps.clone();
            wide.chroma_info.chroma_format = chroma;
            wide.chroma_info.qpprime_y_zero_transform_bypass_flag = true;
            wide.chroma_info.bit_depth_luma_minus8 = 6;
            validate_sps(&wide).unwrap();
            wide.chroma_info.bit_depth_luma_minus8 = 7;
            let refused = validate_sps(&wide).unwrap_err().to_string();
            assert!(refused.contains("samples of 15 bits"), "{refused}");
        }
        let mut deep_chroma = sps.clone();
        deep_chroma.chroma_info.bit_depth_chroma_minus8 = 9;
        assert!(validate_sps(&deep_chroma).is_err());

        for mb_adaptive_frame_field_flag in [false, true] {
            let mut fields = sps.clone();
            fields.frame_mbs_flags = FrameMbsFlags::Fields { mb_adaptive_frame_field_flag };
            validate_sps(&fields).unwrap();
        }

        pps.slice_groups = Some(h264_reader::nal::pps::SliceGroup::Dispersed {
            num_slice_groups_minus1: 1,
        });
        assert!(validate_pps(&pps).unwrap_err().to_string().contains("FMO"));
    }

    /// 7.4.2.1.1: `frame_crop_left_offset` is at most
    /// `PicWidthInSamplesL / CropUnitX - (frame_crop_right_offset + 1)`, and
    /// likewise from top to bottom, so at least two luma samples are left each
    /// way.
    #[test]
    fn a_crop_that_leaves_no_picture_is_refused() {
        use h264_reader::nal::sps::FrameCropping;

        let (mut sps, _) = camera_parameter_sets();
        let columns = (sps.pic_width_in_mbs_minus1 + 1) * 8;
        let rows = (sps.pic_height_in_map_units_minus1 + 1) * 8;
        for (horizontal, vertical, allowed) in [
            (columns - 1, 0, true),
            (columns, 0, false),
            (columns + 1, 0, false),
            (0, rows - 1, true),
            (0, rows, false),
            (0, rows + 1, false),
        ] {
            for (left, top) in [(0, 0), (horizontal, vertical), (horizontal / 2, vertical / 2)] {
                sps.frame_cropping = Some(FrameCropping {
                    left_offset: left,
                    right_offset: horizontal - left,
                    top_offset: top,
                    bottom_offset: vertical - top,
                });
                let result = validate_sps(&sps);
                assert_eq!(result.is_ok(), allowed, "{:?}: {result:?}", sps.frame_cropping);
            }
        }
    }

    #[test]
    fn empty_nal_units_are_skipped() {
        // Two start codes with nothing, or only padding, between them.
        for start in [&[0, 0, 1, 0, 0, 1][..], &[0, 0, 1, 0, 0, 0, 1], &[0, 0, 0, 1]] {
            assert!(Frontend::new().parse_access_unit(start).unwrap().is_empty());
        }
        let mut padded = vec![0, 0, 1];
        padded.extend_from_slice(CAMERA_FIXTURE);
        let unit = annexb::access_units(&padded)[0];
        assert!(!Frontend::new().parse_access_unit(unit).unwrap().is_empty());
    }

    #[test]
    fn cavlc_slice_parses_and_starts_at_the_header_end() {
        use h264_reader::rbsp::{BitRead, BitReaderError, Numeric, Primitive, self};

        struct Counting<R> {
            inner: R,
            bits: usize,
        }
        impl<R: BitRead> BitRead for Counting<R> {
            fn read_ue(&mut self, name: &'static str) -> Result<u32, BitReaderError> {
                let mut zeros = 0u32;
                while !self.read_bool(name)? {
                    zeros += 1;
                    if zeros > 31 {
                        return Err(BitReaderError::ExpGolombTooLarge(name));
                    }
                }
                if zeros == 0 {
                    Ok(0)
                } else {
                    Ok((1 << zeros) - 1 + self.read::<u32>(zeros, name)?)
                }
            }
            fn read_se(&mut self, name: &'static str) -> Result<i32, BitReaderError> {
                let value = self.read_ue(name)?;
                let sign = ((value & 1) as i32 * 2) - 1;
                Ok(((value >> 1) as i32 + (value & 1) as i32) * sign)
            }
            fn read_bool(&mut self, name: &'static str) -> Result<bool, BitReaderError> {
                let value = self.inner.read_bool(name)?;
                self.bits += 1;
                Ok(value)
            }
            fn read<U: Numeric>(
                &mut self,
                bit_count: u32,
                name: &'static str,
            ) -> Result<U, BitReaderError> {
                let value = self.inner.read(bit_count, name)?;
                self.bits += bit_count as usize;
                Ok(value)
            }
            fn read_to<V: Primitive>(&mut self, name: &'static str) -> Result<V, BitReaderError> {
                let value = self.inner.read_to(name)?;
                self.bits += std::mem::size_of::<V>() * 8;
                Ok(value)
            }
            fn skip(&mut self, bit_count: u32, name: &'static str) -> Result<(), BitReaderError> {
                self.inner.skip(bit_count, name)?;
                self.bits += bit_count as usize;
                Ok(())
            }
            fn has_more_rbsp_data(&mut self, name: &'static str) -> Result<bool, BitReaderError> {
                self.inner.has_more_rbsp_data(name)
            }
            fn finish_rbsp(self) -> Result<(), BitReaderError> {
                self.inner.finish_rbsp()
            }
            fn finish_sei_payload(self) -> Result<(), BitReaderError> {
                self.inner.finish_sei_payload()
            }
        }

        let (sps, mut pps) = camera_parameter_sets();
        pps.entropy_coding_mode_flag = false;

        let mut context = Context::default();
        context.put_seq_param_set(sps);
        context.put_pic_param_set(pps);

        // The fixture's first VCL NAL is an I slice. Its slice-header grammar
        // is unchanged by entropy_coding_mode_flag, so pairing it with the
        // modified PPS provides a checked-in CAVLC header without requiring
        // the OpenH264 encoder or entering macroblock decoding.
        let slice = annexb::nal_units(CAMERA_FIXTURE)
            .find(|nal| {
                nal.first()
                    .is_some_and(|header| matches!(header & 0x1f, 1 | 5))
            })
            .expect("fixture VCL slice missing");
        let parsed = slice::parse(&context, slice).expect("CAVLC slice should parse");
        assert!(!parsed.info.cabac, "slice should be marked CAVLC");

        let nal_header = h264_reader::nal::NalHeader::new(slice[0]).expect("header");
        let rbsp = rbsp::decode_nal(slice).expect("rbsp");
        let mut bits = Counting {
            inner: rbsp::BitReader::new(&rbsp[..]),
            bits: 0,
        };
        h264_reader::nal::slice::SliceHeader::from_bits(&context, &mut bits, nal_header)
            .expect("slice header");
        let header_end = bits.bits;
        assert_eq!(
            parsed.data.as_slice(),
            &rbsp[header_end / 8..],
            "CAVLC data should begin at the header's byte"
        );
        assert_eq!(
            parsed.bit_offset as usize,
            header_end % 8,
            "CAVLC data should begin at the header's bit"
        );
    }

    /// Eight pictures, each predicting from the ones before it.
    const P_CHAIN: &[u8] =
        include_bytes!("../../../tests/fixtures/x264-352x288-p4x4-cabac.h264");

    /// Everything a decoder gives for `data`: a checksum per picture, or the
    /// error in its place.
    fn outcome(frontend: &mut Frontend, data: &[u8]) -> Vec<Result<u64, String>> {
        let mut results = Vec::new();
        let mut take = |result: Result<Vec<Frame>, Error>| {
            let more = !matches!(&result, Ok(frames) if frames.is_empty());
            match result {
                Ok(frames) => results.extend(frames.iter().map(|frame| {
                    let samples = frame.planes.iter().flatten();
                    Ok(samples.fold(0u64, |sum, &sample| {
                        sum.wrapping_mul(31).wrapping_add(u64::from(sample))
                    }))
                })),
                Err(error) => results.push(Err(error.to_string())),
            }
            more
        };
        for unit in annexb::access_units(data) {
            take(frontend.decode_access_unit(unit, Duration::ZERO));
        }
        while take(frontend.flush()) {}
        results
    }

    /// A bug in the decoder must not hang whoever waits for its picture, nor
    /// take the pictures before it along.
    #[test]
    fn a_panic_in_a_job_is_an_error_in_its_place() {
        let good = outcome(&mut Frontend::new(), P_CHAIN);
        for threads in [2, 3, 8] {
            let mut frontend = Frontend::with_threads(threads);
            frontend.panicking_id = Some(3);
            let (sender, receiver) = std::sync::mpsc::channel();
            std::thread::spawn(move || sender.send(outcome(&mut frontend, P_CHAIN)));
            let results = receiver
                .recv_timeout(Duration::from_secs(60))
                .expect("the decoder hangs");
            assert_eq!(results.len(), good.len());
            assert_eq!(results[..3], good[..3]);
            let error = results[3].as_ref().unwrap_err();
            assert!(error.contains("a test asked for this panic"), "{error}");
            // Nothing is left to predict from, as after any other failure.
            assert!(results[4..].iter().all(Result::is_err));
        }
    }

    /// However long the stream, there are never more pictures in the works
    /// than workers, one and a half per thread, nor more buffers than those and
    /// the reference pictures need.
    #[test]
    fn memory_is_bounded_by_threads_and_reference_pictures() {
        for (threads, most_pictures) in [(1, 1), (2, 3), (5, 8)] {
            let mut frontend = Frontend::with_threads(threads);
            for _ in 0..3 {
                for unit in annexb::access_units(P_CHAIN) {
                    frontend.decode_access_unit(unit, Duration::ZERO).unwrap();
                    assert!(frontend.in_flight.len() <= most_pictures);
                }
            }
            while !frontend.flush().unwrap().is_empty() {}
            let config = frontend.sequence.config.unwrap();
            let (bands, workspaces) = (
                Arc::clone(&frontend.buffers.bands),
                Arc::clone(&frontend.buffers.workspaces),
            );
            drop(frontend);
            // Now everything that was ever allocated is back.
            let per_picture = config.height_mbs;
            assert!((1..=most_pictures).contains(&workspaces.len()), "{}", workspaces.len());
            // The buffer holds `max_refs` pictures, and every picture in
            // flight can be one more, or hold on to one that left the buffer.
            let most = (config.max_refs + 2 * most_pictures) * per_picture;
            assert!((per_picture..=most).contains(&bands.len()), "{}", bands.len());
        }
    }

    /// The pictures after a failure were already on their way. They have to be
    /// made again without it, which is what one thread does by itself.
    #[test]
    fn pictures_after_a_failure_are_planned_again() {
        let mut damaged = Vec::new();
        for (index, unit) in annexb::access_units(P_CHAIN).into_iter().enumerate() {
            let end = if index == 2 { unit.len() - 6 } else { unit.len() };
            damaged.extend_from_slice(&unit[..end]);
        }
        // The same clip again: it starts with an IDR picture and is whole.
        damaged.extend_from_slice(P_CHAIN);
        let mut frontend = Frontend::new();
        let alone = outcome(&mut frontend, &damaged);
        let next_id = frontend.sequence.next_id;
        assert!(alone[2].is_err() && alone[3..8].iter().all(Result::is_err));
        assert_eq!(alone[8..], outcome(&mut Frontend::new(), P_CHAIN)[..]);
        for threads in [2, 4, 16] {
            let mut frontend = Frontend::with_threads(threads);
            assert_eq!(outcome(&mut frontend, &damaged), alone);
            // Picture ids show up in error messages, so planning a picture
            // again must not use up another one.
            assert_eq!(frontend.sequence.next_id, next_id, "{threads} threads");
        }
    }
}
