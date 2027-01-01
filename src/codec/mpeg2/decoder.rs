//! Packets in, frames out in the order they are shown: ITU-T H.262, 6.1.1 and
//! 7.12.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use super::bits::Bits;
use super::header::{extension, start, Matrices, PictureHeader, PictureKind, Sequence, Structure};
use super::output::{Rows, Showing, Shown};
use super::picture::{Band, Layout, Reference, Sizes, Stored};
use super::slice::{PictureJob, Side, SliceData};
use super::units::{units, Unit};
use crate::codec::crew::{pause, Crew};
use crate::codec::frame_threads::{BandWriter, Stash, Task};
use crate::media::{Decoder, Frame, Packet};
use crate::Error;

/// Rows of macroblocks that are handed over at once when several pictures are
/// decoded at the same time. With one thread it is the whole picture.
const ROWS_PER_BAND: usize = 2;

/// Decodes MPEG-1 and MPEG-2 video one packet at a time.
///
/// A packet is a frame, as one picture or as two fields, with the headers in
/// front of it. The two fields can also come in two packets.
///
/// [`Self::new`] decodes on the caller's thread. [`Self::with_threads`] decodes
/// several pictures at once and returns the same frames, only later.
#[derive(Default)]
pub struct Frontend {
    /// The sequence header that counts, with its extensions.
    sequence: Option<Sequence>,
    /// One that came after the last picture. Extensions can still follow.
    new_sequence: Option<Sequence>,
    /// The matrices as they are now. A picture can change them.
    matrices: Arc<Matrices>,
    /// The header of the picture whose slices come next.
    picture: Option<NewPicture>,
    /// Whether the last group header says that its first B pictures need
    /// nothing from before it.
    is_closed_group: bool,
    /// The first field of a frame whose second one is still to come.
    half: Option<Half>,
    /// The last two frames others are predicted from, the newer one last.
    references: [Option<Reference>; 2],
    /// The newer one of them, until its turn to be shown.
    held: Option<Task<Shown>>,
    /// Frames in the order they are shown, some of them not decoded yet.
    in_flight: VecDeque<Task<Shown>>,
    ready: VecDeque<Result<Shown, Error>>,
    keeps_chroma: bool,
    stash: Arc<Stash<Band>>,
    crew: Crew,
}

/// A picture while its slices are collected.
struct NewPicture {
    header: PictureHeader,
    slices: Vec<SliceData>,
    /// Whether a sequence header came right before it.
    is_entry: bool,
}

/// One field that is decoded, or being decoded.
struct Half {
    header: PictureHeader,
    parity: usize,
    layout: Layout,
    picture: Stored,
    missing: Task<u32>,
    pts: Duration,
}

impl Frontend {
    /// A decoder that uses only the caller's thread.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that keeps up to `threads` processors busy, each with a
    /// picture of its own. 1 is the same as [`Self::new`], and 0 means as many
    /// as there are. See [`Crew`].
    ///
    /// The frames are the same as with one thread and in the same order, but
    /// they may come out of a later call.
    pub fn with_threads(threads: usize) -> Self {
        Self { crew: Crew::new(threads), ..Self::default() }
    }

    /// Leaves the chroma of 4:2:2 video as it is. The chroma planes then have
    /// as many lines as luma, which nothing else that takes a [`Frame`]
    /// expects.
    pub fn keep_chroma(mut self) -> Self {
        self.keeps_chroma = true;
        self
    }

    /// The last sequence header, as soon as there was a picture behind it.
    pub fn sequence(&self) -> Option<&Sequence> {
        self.sequence.as_ref()
    }

    /// Reads the headers that a container keeps apart from the packets.
    pub fn configure(&mut self, headers: &[u8]) {
        for unit in units(headers).filter(|unit| unit.code != start::PICTURE) {
            self.take_header(unit, headers);
        }
    }

    /// One packet with its presentation time. Returns the frames that are
    /// ready, each with the time of the packet it came from.
    pub fn decode_packet(&mut self, packet: &[u8], pts: Duration) -> Result<Vec<Frame>, Error> {
        let shown = self.decode_shown(packet, pts)?;
        Ok(shown.into_iter().map(|shown| shown.frame).collect())
    }

    /// As [`Self::decode_packet`], with what is known about each frame.
    pub fn decode_shown(&mut self, packet: &[u8], pts: Duration) -> Result<Vec<Shown>, Error> {
        let data: Arc<[u8]> = packet.into();
        for unit in units(packet) {
            match unit.code {
                start::PICTURE => {
                    self.start_picture(&data, pts)?;
                    let is_entry = self.settle_sequence();
                    let header = PictureHeader::read(&data[unit.start..unit.end]);
                    self.picture =
                        header.map(|header| NewPicture { header, slices: Vec::new(), is_entry });
                }
                start::FIRST_SLICE..=start::LAST_SLICE => self.take_slice(unit, &data),
                _ => {
                    if matches!(unit.code, start::SEQUENCE | start::GROUP) {
                        self.start_picture(&data, pts)?;
                    }
                    self.take_header(unit, &data);
                }
            }
        }
        self.start_picture(&data, pts)?;
        while self.in_flight.front_mut().is_some_and(Task::is_done)
            || self.in_flight.len() > self.crew.at_once()
        {
            self.finish_oldest();
        }
        self.take_ready()
    }

    /// The frames still waiting at the end of the stream. What comes after it
    /// starts afresh.
    pub fn flush_shown(&mut self) -> Result<Vec<Shown>, Error> {
        self.show_everything();
        while !self.in_flight.is_empty() {
            self.finish_oldest();
        }
        self.take_ready()
    }

    /// Ends what cannot go on: a frame with one field, and the references.
    fn show_everything(&mut self) {
        if let Some(half) = self.half.take() {
            self.finish_single_field(half);
        }
        self.in_flight.extend(self.held.take());
        self.references = [None, None];
    }

    fn finish_oldest(&mut self) {
        if let Some(task) = self.in_flight.pop_front() {
            self.ready.push_back(task.wait());
        }
    }

    /// The frames up to the first error, or that error if it comes first.
    fn take_ready(&mut self) -> Result<Vec<Shown>, Error> {
        let mut frames = Vec::new();
        while let Some(next) = self.ready.pop_front() {
            match next {
                Ok(frame) => frames.push(frame),
                Err(error) if frames.is_empty() => return Err(error),
                Err(error) => {
                    self.ready.push_front(Err(error));
                    break;
                }
            }
        }
        Ok(frames)
    }

    /// Takes everything but pictures and slices.
    fn take_header(&mut self, unit: Unit, data: &[u8]) {
        let data = &data[unit.start..unit.end];
        match unit.code {
            start::SEQUENCE => self.new_sequence = Sequence::read(data),
            start::EXTENSION => match (&mut self.new_sequence, &mut self.picture) {
                (Some(sequence), _) => sequence.extend(data),
                (None, Some(picture)) if picture.slices.is_empty() => {
                    let mut bits = Bits::new(data);
                    match bits.read(4) {
                        extension::PICTURE_CODING => picture.header.read_extension(&mut bits),
                        extension::QUANT_MATRIX => {
                            Arc::make_mut(&mut self.matrices).read_extension(&mut bits);
                        }
                        _ => {}
                    }
                }
                _ => {}
            },
            // The flag is behind the time code.
            start::GROUP => self.is_closed_group = data.get(3).is_some_and(|byte| byte & 0x40 != 0),
            _ => {}
        }
    }

    /// Makes a new sequence header count, if there is one. Returns whether
    /// there was.
    fn settle_sequence(&mut self) -> bool {
        let Some(new) = self.new_sequence.take() else { return false };
        self.matrices = Arc::new(new.matrices.clone());
        if let Some(old) = &self.sequence {
            // MPEG-2 video does not become MPEG-1: the extension was lost.
            if new.is_mpeg1 && !old.is_mpeg1 {
                return true;
            }
            if !new.has_format_of(old) {
                self.show_everything();
            }
        }
        self.sequence = Some(new);
        true
    }

    fn take_slice(&mut self, unit: Unit, data: &[u8]) {
        let (Some(picture), Some(sequence)) = (&mut self.picture, &self.sequence) else { return };
        let mut row = usize::from(unit.code) - 1;
        if sequence.height > 2800 && !sequence.is_mpeg1 {
            // Three more bits for tall pictures.
            row += usize::from(data.get(unit.start).copied().unwrap_or(0) >> 5) << 7;
        }
        picture.slices.push(SliceData { row, start: unit.start, end: unit.end });
    }

    /// Hands in the picture whose slices were collected. Pictures that cannot
    /// be decoded because the stream begins in the middle are left out.
    fn start_picture(&mut self, data: &Arc<[u8]>, pts: Duration) -> Result<(), Error> {
        // The slices can come in the next packet.
        if self.picture.as_ref().is_none_or(|picture| picture.slices.is_empty()) {
            return Ok(());
        }
        let (Some(picture), Some(sequence)) = (self.picture.take(), &self.sequence) else {
            return Ok(());
        };
        if sequence.chroma_format == 3 {
            return Err(Error::Decode("MPEG-2 video with 4:4:4 chroma is not supported".into()));
        }
        if sequence.is_scalable {
            return Err(Error::Decode("scalable MPEG-2 video is not supported".into()));
        }
        let NewPicture { mut header, mut slices, is_entry } = picture;
        if header.is_mpeg1 && !sequence.is_mpeg1 {
            // Its extension was lost, and nothing can be read without it.
            return Ok(());
        }
        if sequence.is_progressive {
            // It has no fields, 6.3.5, and maybe an odd number of rows.
            header.structure = Structure::Frame;
        }
        slices.sort_by_key(|slice| slice.row);
        let layout = Layout::of(sequence);

        // The second field has the lines that the first one has not, and either
        // both can be predicted from or none.
        let first = self.half.take_if(|half| {
            header.structure == Structure::Field(1 - half.parity)
                && header.is_reference() == half.header.is_reference()
        });
        if let Some(half) = self.half.take() {
            self.finish_single_field(half);
        }
        let first_field = first.as_ref().map(|half| (half.parity, &half.picture));
        let Some(sides) = self.sides(&header, layout, first_field, is_entry) else {
            // A first field without its second one is of no use either.
            return Ok(());
        };

        let is_frame = header.structure == Structure::Frame;
        let rows = if is_frame { layout.rows } else { layout.rows / 2 };
        let rows_per_band = (self.crew.at_once() > 1).then_some(ROWS_PER_BAND);
        let store = || Stored::new(layout, rows, rows_per_band, &self.stash);
        let new_job = |sizes: Sizes, writer: Option<BandWriter<Band>>| PictureJob {
            header: header.clone(),
            layout,
            matrices: Arc::clone(&self.matrices),
            data: Arc::clone(data),
            slices,
            sides,
            sizes,
            writer,
        };
        // The first field of two says how the frame is shown, and when.
        let (shown_header, shown_pts) = match &first {
            Some(half) => (&half.header, half.pts),
            None => (&header, pts),
        };
        let show = Showing::new(shown_header, layout, shown_pts, self.keeps_chroma);
        match (header.structure, first) {
            // A frame that is shown as it is stored is copied out while it is
            // decoded.
            (Structure::Frame, _) if !show.halves_chroma() => {
                let (frame, job) = if header.is_reference() {
                    let (target, writer) = store();
                    let job = new_job(target.sizes(), Some(writer));
                    (Some(Reference::Frame(target)), job)
                } else {
                    // Nothing else reads it.
                    (None, new_job(Sizes::single_rows(rows), None))
                };
                let mut rows = Rows::new(&layout);
                let task = self.crew.run(move |stop| {
                    let missing = job.run(Some(&mut rows), stop)?;
                    Ok(show.rows(rows, missing))
                });
                self.take_frame(frame, task);
            }
            (Structure::Frame, _) => {
                let (target, writer) = store();
                let job = new_job(target.sizes(), Some(writer));
                let frame = Reference::Frame(target);
                let decoded = frame.clone();
                let task =
                    self.crew.run(move |stop| Ok(show.frame(&decoded, job.run(None, stop)?)));
                self.take_frame(header.is_reference().then_some(frame), task);
            }
            (Structure::Field(parity), None) => {
                let (target, writer) = store();
                let job = new_job(target.sizes(), Some(writer));
                let missing = self.crew.run(move |stop| job.run(None, stop));
                self.half = Some(Half { header, parity, layout, picture: target, missing, pts });
            }
            (Structure::Field(parity), Some(half)) => {
                let (target, writer) = store();
                let job = new_job(target.sizes(), Some(writer));
                let mut fields = [half.picture, target];
                fields.swap(0, parity ^ 1);
                let frame = Reference::Fields(fields);
                let decoded = frame.clone();
                let missing = half.missing;
                let task = self.crew.run(move |stop| {
                    let missing = job.run(None, stop)? + pause(|| missing.wait())?;
                    Ok(show.frame(&decoded, missing))
                });
                self.take_frame(half.header.is_reference().then_some(frame), task);
            }
        }
        Ok(())
    }

    /// Puts a frame in the order of showing, 6.1.1.11: a B picture is shown
    /// before the frame that was sent before it, any other after that. `frame`
    /// is `None` for a B picture, which nothing refers to.
    fn take_frame(&mut self, frame: Option<Reference>, task: Task<Shown>) {
        let Some(frame) = frame else {
            self.in_flight.push_back(task);
            return;
        };
        self.in_flight.extend(self.held.take());
        self.references.rotate_left(1);
        self.references[1] = Some(frame);
        if self.sequence.as_ref().is_some_and(|sequence| sequence.low_delay) {
            self.in_flight.push_back(task);
        } else {
            self.held = Some(task);
        }
    }

    /// Ends a frame of which only one field came. It gets the lines of that
    /// twice.
    fn finish_single_field(&mut self, half: Half) {
        let frame = Reference::Fields([half.picture.clone(), half.picture]);
        let show = Showing::new(&half.header, half.layout, half.pts, self.keeps_chroma);
        let (missing, decoded) = (half.missing, frame.clone());
        let task = self.crew.run(move |_| Ok(show.frame(&decoded, pause(|| missing.wait())?)));
        self.take_frame(half.header.is_reference().then_some(frame), task);
    }

    /// What a picture is predicted from, 7.6.2. `first` is the first field of
    /// the same frame with its parity. `None` if that is not there.
    fn sides(
        &self,
        header: &PictureHeader,
        layout: Layout,
        first: Option<(usize, &Stored)>,
        is_entry: bool,
    ) -> Option<[Option<Side>; 2]> {
        let is_frame = header.structure == Structure::Frame;
        let side = |frame: &Reference| Side {
            frame: is_frame.then(|| frame.frame()),
            fields: [frame.field(0), frame.field(1)],
        };
        let [older, newer] = &self.references;
        match header.kind {
            PictureKind::Bidirectional => match (older, newer) {
                (Some(older), Some(newer)) => Some([Some(side(older)), Some(side(newer))]),
                // It only needs the one after it.
                (None, Some(newer)) if self.is_closed_group => {
                    Some([Some(side(newer)), Some(side(newer))])
                }
                _ => None,
            },
            PictureKind::Predicted | PictureKind::Intra | PictureKind::DcOnly => {
                let mut forward = newer.as_ref().map(side);
                if let Some((parity, field)) = first {
                    // The newest fields are this one and the one with other
                    // lines of the frame before.
                    let field = Reference::Fields([field.clone(), field.clone()]).field(0);
                    let forward = forward.get_or_insert_with(|| Side {
                        frame: None,
                        fields: [field.clone(), field.clone()],
                    });
                    forward.fields[parity] = field;
                }
                if forward.is_none() && header.kind == PictureKind::Predicted {
                    // Without any intra picture a stream can still build up its
                    // picture bit by bit. It then has sequence headers in front
                    // of pictures that are predicted.
                    if !is_entry {
                        return None;
                    }
                    let (grey, _) = Stored::new(layout, layout.rows, None, &self.stash);
                    forward = Some(side(&Reference::Frame(grey)));
                }
                Some([forward, None])
            }
        }
    }
}

impl Decoder for Frontend {
    fn decode(&mut self, pkt: &Packet) -> Result<Vec<Frame>, Error> {
        self.decode_packet(&pkt.data, pkt.pts)
    }

    fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        Ok(self.flush_shown()?.into_iter().map(|shown| shown.frame).collect())
    }
}
