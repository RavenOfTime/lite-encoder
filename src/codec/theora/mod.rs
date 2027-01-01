//! Theora decoder.
//!
//! Built from the Theora Specification of the Xiph.Org Foundation. Section
//! numbers in this module are those of the specification. The parts, in the order
//! a picture goes through them:
//!
//! - [`header`]: the three packets in front of the pictures, which have nearly all
//!   tables that decoding needs (6), and the start of a picture (7.1);
//! - [`syntax`]: which blocks are coded and how they are predicted (7.2 to 7.6);
//! - [`tokens`]: their coefficients (7.7);
//! - [`dc`]: the prediction of the means of blocks from each other (7.8);
//! - [`predict`]: from other pictures (7.9.1), and [`transform`] (7.9.3);
//! - [`loop_filter`] (7.10).
//!
//! `job` puts them together for a picture, [`picture`] holds its samples, and
//! [`layout`] knows the orders that blocks come in (2). This module has what goes
//! on from picture to picture. [`frontend`] is what players want.

pub mod bits;
pub mod dc;
pub mod frontend;
pub mod header;
mod job;
pub mod layout;
pub mod loop_filter;
pub mod picture;
pub mod predict;
pub mod syntax;
pub mod tables;
pub mod tokens;
pub mod transform;

pub use frontend::Frontend;
pub use header::{header_number, is_key_frame, is_setup, Headers, Info};

use std::collections::VecDeque;
use std::sync::Arc;

use crate::codec::ffv1::{AnyPicture, Colours, Form, Layout as PlanarLayout, Planar};
use crate::codec::frame_threads::{thread_count, Stash, Task, Workers};
use crate::codec::jpeg::YuvKind;
use crate::media::Frame;
use crate::Error;
use header::damaged;
use job::{JobMemory, PictureJob};
use layout::Layout;
use picture::{new_picture, Band, Picture, Shown};

/// A decoded picture, as it is shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TheoraPicture {
    pub width: u32,
    pub height: u32,
    /// How often chroma halves the width and the height.
    pub chroma_shifts: (u32, u32),
    /// Y, Cb and Cr, without anything between the lines.
    pub planes: [Vec<u8>; 3],
}

impl TheoraPicture {
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (across, down) = if plane == 0 { (0, 0) } else { self.chroma_shifts };
        (self.width.div_ceil(1 << across) as usize, self.height.div_ceil(1 << down) as usize)
    }

    /// In the form that is asked for, at the time 0.
    pub fn into_form(self, form: Form) -> AnyPicture {
        let (width, height) = (self.width, self.height);
        if self.chroma_shifts == (1, 1) && form != Form::Whole {
            let strides = [0, 1, 2].map(|plane| self.plane_size(plane).0);
            let pts = Default::default();
            return AnyPicture::Eight(Frame { pts, width, height, planes: self.planes, strides, concealed_macroblocks: 0 });
        }
        let (across, down) = self.chroma_shifts;
        let picture = Planar {
            pts: Default::default(),
            width,
            height,
            layout: PlanarLayout { colours: Colours::Yuv { across, down }, alpha: false },
            bits: 8,
            planes: self.planes.iter().map(|plane| plane.iter().copied().map(u16::from).collect()).collect(),
            concealed_macroblocks: 0,
        };
        // There is no RGB to make YUV of.
        picture.into_form(form, YuvKind::of_video(Default::default(), 0))
    }
}

/// Decodes Theora packets.
///
/// The first three packets are headers, and so are three more wherever a new
/// stream follows the old one. They have no picture. Every other packet has one,
/// if it is empty the last one once more.
///
/// With [`Self::decode`] each packet gives its picture before the next one is
/// looked at. To decode several at once, make the decoder with
/// [`Self::with_threads`], hand the packets in with [`Self::start`], and collect
/// the same results in the same order with [`Self::take_finished`] and
/// [`Self::wait`].
///
/// A packet that cannot be decoded is an error, and it changes nothing: the next
/// one goes on from what the last good one left.
#[derive(Default)]
pub struct TheoraDecoder {
    state: State,
    buffers: Buffers,
    /// Packets being decoded, oldest first.
    ///
    /// Before `workers`, so that dropping the decoder cancels the jobs first and
    /// then only waits for threads that are about to end.
    in_flight: VecDeque<Packet>,
    workers: Workers,
    /// Results that were not asked for yet.
    finished: VecDeque<Outcome>,
}

/// What a packet comes to.
type Outcome = Result<Option<TheoraPicture>, Error>;

/// What earlier packets leave behind for the ones after them. The samples may
/// still be on their way.
#[derive(Clone, Default)]
struct State {
    stream: Option<(Arc<Headers>, Arc<Layout>)>,
    /// The headers of a new stream, as far as they are there.
    next: Vec<Arc<[u8]>>,
    /// The last picture and the golden one, from the first key frame on.
    references: Option<[Arc<Picture>; 2]>,
}

/// Buffers of finished pictures, to be used again.
#[derive(Default)]
struct Buffers {
    bands: [Arc<Stash<Band>>; 3],
    memories: Arc<Stash<JobMemory>>,
}

/// A packet that was handed in and has not given its result yet.
struct Packet {
    /// Kept in case it has to be planned again.
    data: Arc<[u8]>,
    /// `None` for a header.
    task: Option<Task<TheoraPicture>>,
    /// It failed at once.
    error: Option<Error>,
    /// What to go on from if the job fails.
    before: State,
}

impl TheoraDecoder {
    /// A decoder that uses only the caller's thread.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that works on up to `threads` pictures at once, each on a thread
    /// of its own. 1 is the same as [`Self::new`].
    ///
    /// 0 means as many as keep every available processor busy.
    pub fn with_threads(threads: usize) -> Self {
        TheoraDecoder { workers: Workers::new(thread_count(threads)), ..Self::default() }
    }

    /// Takes the three headers in one piece, as [`Track::extra_data`] has them.
    ///
    /// [`Track::extra_data`]: crate::media::Track::extra_data
    pub fn configure(&mut self, setup_data: &[u8]) -> Result<(), Error> {
        self.state = State { stream: Some(self.stream(Headers::from_setup_data(setup_data)?)), ..State::default() };
        Ok(())
    }

    /// What the stream says about itself.
    pub fn info(&self) -> Option<&Info> {
        self.state.stream.as_ref().map(|(headers, _)| &headers.info)
    }

    /// Decodes one packet and returns its picture, or `None` for a header. Not to
    /// be mixed with [`Self::start`].
    pub fn decode(&mut self, packet: &[u8]) -> Result<Option<TheoraPicture>, Error> {
        self.start(packet);
        self.wait().unwrap_or(Ok(None))
    }

    /// Hands in one packet. Waits first if as many pictures are being decoded as
    /// there are threads, which bounds the memory.
    ///
    /// Each packet gives one result, an error included.
    pub fn start(&mut self, packet: &[u8]) {
        while self.in_flight.len() >= self.workers.at_once() {
            self.finish_oldest();
        }
        self.plan(packet.into());
    }

    /// The result of the oldest packet that has not given one, if it is there
    /// already.
    pub fn take_finished(&mut self) -> Option<Result<Option<TheoraPicture>, Error>> {
        while self.in_flight.front_mut().is_some_and(|packet| packet.task.as_mut().is_none_or(Task::is_done)) {
            self.finish_oldest();
        }
        self.finished.pop_front()
    }

    /// The same, but waits for it. `None` once every packet has given its result.
    pub fn wait(&mut self) -> Option<Result<Option<TheoraPicture>, Error>> {
        if self.finished.is_empty() {
            self.finish_oldest();
        }
        self.finished.pop_front()
    }

    fn stream(&mut self, headers: Headers) -> (Arc<Headers>, Arc<Layout>) {
        let layout = Layout::new(&headers.info);
        if self.state.stream.as_ref().is_some_and(|(_, old)| **old != layout) {
            // Buffers of another size would only take up memory.
            self.buffers.bands = Default::default();
        }
        (Arc::new(headers), Arc::new(layout))
    }

    /// Works out everything about a packet that comes from the ones before it,
    /// and hands it to the workers.
    fn plan(&mut self, data: Arc<[u8]>) {
        let before = self.state.clone();
        let (task, error) = match self.plan_packet(&data) {
            Ok(task) => (task, None),
            Err(error) => {
                self.state = before.clone();
                (None, Some(error))
            }
        };
        self.in_flight.push_back(Packet { data, task, error, before });
    }

    fn plan_packet(&mut self, data: &Arc<[u8]>) -> Result<Option<Task<TheoraPicture>>, Error> {
        if let Some(number) = header_number(data) {
            self.take_header(number, data)?;
            return Ok(None);
        }
        let Some(is_key) = is_key_frame(data) else {
            return Err(damaged("a packet that is not a picture"));
        };
        let Some((headers, layout)) = self.state.stream.clone() else {
            return Err(damaged("the headers are missing"));
        };
        let references = self.state.references.clone().filter(|_| !is_key);
        if references.is_none() && !is_key {
            return Err(Error::Decode("a Theora stream has to start with a key frame".into()));
        }
        if let (Some([last, _]), true) = (&references, data.is_empty()) {
            let last = Arc::clone(last);
            return Ok(Some(self.workers.run(move |_| Ok(shown(&headers.info, copied(&headers.info, &last))))));
        }
        let (picture, samples) = new_picture(&layout, &self.buffers.bands);
        let picture = Arc::new(picture);
        let golden = references.as_ref().map_or(&picture, |[_, golden]| golden);
        self.state.references = Some([Arc::clone(&picture), Arc::clone(golden)]);
        let job = PictureJob { data: Arc::clone(data), headers: Arc::clone(&headers), layout, references, samples };
        let memories = Arc::clone(&self.buffers.memories);
        Ok(Some(self.workers.run(move |stop| {
            let mut memory = memories.take().unwrap_or_default();
            let planes = job.run(&mut memory, stop);
            memories.put(memory);
            Ok(shown(&headers.info, planes?))
        })))
    }

    /// The headers of a new stream take effect with the last of them.
    fn take_header(&mut self, number: usize, data: &Arc<[u8]>) -> Result<(), Error> {
        if number == 0 {
            self.state.next.clear();
        }
        if self.state.next.len() != number {
            return Err(damaged("a header is missing"));
        }
        self.state.next.push(Arc::clone(data));
        if let [info, comments, setup] = &self.state.next[..] {
            let headers = Headers::parse([info, comments, setup])?;
            self.state = State { stream: Some(self.stream(headers)), ..State::default() };
        }
        Ok(())
    }

    /// Waits for the oldest packet in flight and puts its result into `finished`.
    fn finish_oldest(&mut self) {
        let Some(Packet { task, error, before, .. }) = self.in_flight.pop_front() else {
            return;
        };
        let result = match (task, error) {
            (_, Some(error)) => Err(error),
            (None, None) => Ok(None),
            (Some(task), None) => task.wait().map(Some).inspect_err(|_| self.plan_again(before)),
        };
        self.finished.push_back(result);
    }

    /// Plans everything in flight again, after a picture failed and left `state`
    /// behind.
    ///
    /// By the time a job fails, the pictures after it have been planned as if it
    /// had not. This is rare, and it keeps the output the same for any number of
    /// threads.
    fn plan_again(&mut self, state: State) {
        self.state = state;
        let later: Vec<Packet> = self.in_flight.drain(..).collect();
        // All of them end before the first new one starts, so there are never
        // more pictures in memory than threads.
        for task in later.iter().filter_map(|packet| packet.task.as_ref()) {
            task.cancel();
        }
        let mut data = Vec::with_capacity(later.len());
        for packet in later {
            if let Some(task) = packet.task {
                let _ = task.wait();
            }
            data.push(packet.data);
        }
        for data in data {
            self.plan(data);
        }
    }
}

fn shown(info: &Info, planes: [Vec<u8>; 3]) -> TheoraPicture {
    TheoraPicture {
        width: info.width as u32,
        height: info.height as u32,
        chroma_shifts: info.chroma_shifts,
        planes,
    }
}

/// The shown part of a picture that is decoded, or will be.
fn copied(info: &Info, picture: &Picture) -> [Vec<u8>; 3] {
    let shown = Shown::of(info);
    std::array::from_fn(|plane| {
        let (width, height) = shown.plane_size(plane);
        let mut samples = Vec::with_capacity(width * height);
        for line in 0..height {
            let (y, left) = shown.place(plane, picture[plane].size, line);
            samples.extend_from_slice(&picture[plane].line(y)[left..left + width]);
        }
        samples
    })
}
