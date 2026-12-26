//! VP8 decoder.
//!
//! Built from RFC 6386, "VP8 Data Format and Decoding Guide". Section numbers in
//! this module are those of the RFC. The parts, in the order a frame goes through
//! them:
//!
//! - [`header`]: the start of a frame, and what one header leaves for the next
//!   (9, 19.2), read with the decoder in [`bits`] (7);
//! - [`modes`]: how each macroblock is predicted (10, 11, 16, 17);
//! - [`tokens`]: its coefficients (13, 14.1) and [`transform`] (14.3, 14.4);
//! - [`intra`] (12) and [`inter`] (18): the prediction;
//! - [`loop_filter`] (15).
//!
//! `job` puts them together for a picture, `window` and `picture` hold its
//! samples. This module has what goes on from frame to frame: the three pictures
//! that others can predict from (9.7), and the order of the output.

pub mod bits;
pub mod frontend;
pub mod header;
pub mod inter;
pub mod intra;
mod job;
pub mod loop_filter;
pub mod modes;
pub mod picture;
pub mod tables;
pub mod tokens;
pub mod transform;
pub mod window;

use std::collections::VecDeque;
use std::sync::Arc;

use crate::codec::frame_threads::{thread_count, Bands, Stash, Task, Workers};
use crate::media::Frame;
use crate::Error;
use header::{FrameHeader, HeaderState, Refresh};
use job::{JobMemory, PictureJob, SegmentMap};
use picture::{Band, Layout, Picture};

/// Decodes VP8 frames.
///
/// With [`Self::decode`] each packet gives its picture before the next one is
/// looked at. To decode several at once, make the decoder with
/// [`Self::with_threads`], hand the packets in with [`Self::start`], and collect
/// the same results in the same order with [`Self::take_finished`] and
/// [`Self::wait`]. [`frontend::Frontend`] does that for a player.
///
/// The headers and what they say about later frames are dealt with on the
/// caller's thread. What is left of a frame is a [`job::PictureJob`], which can
/// run on another thread while the next frame is looked at.
///
/// A frame that cannot be decoded is an error, and it changes nothing: the next
/// one goes on from what the last good one left.
#[derive(Default)]
pub struct Vp8Decoder {
    state: State,
    buffers: Buffers,
    /// Frames being decoded, oldest first.
    ///
    /// Before `workers`, so that dropping the decoder cancels the jobs first and
    /// then only waits for threads that are about to end.
    in_flight: VecDeque<Packet>,
    workers: Workers,
    /// Results that were not asked for yet.
    finished: VecDeque<Finished>,
    /// The header of the frame in the last result that was asked for.
    header: Option<Arc<FrameHeader>>,
}

/// What earlier frames leave behind for the ones after them. The samples and the
/// segments may still be on their way.
#[derive(Clone, Default)]
struct State {
    header: HeaderState,
    /// The last frame, golden and altref. There are all three from the first key
    /// frame on.
    references: Option<[Arc<Picture>; 3]>,
    /// The segments of the macroblocks if they are not all 0. They last until
    /// there are new ones, also through frames that do not use them (9.3).
    segments: Option<SegmentMap>,
}

/// Buffers of finished pictures, to be used again.
#[derive(Default)]
struct Buffers {
    layout: Option<Layout>,
    bands: Arc<Stash<Band>>,
    segments: Arc<Stash<Vec<u8>>>,
    memories: Arc<Stash<JobMemory>>,
}

/// A frame that was handed in and has not given its result yet.
struct Packet {
    /// Kept in case it has to be planned again.
    data: Arc<[u8]>,
    work: Work,
}

enum Work {
    /// There is no frame in the packet.
    Nothing,
    /// The header had an error.
    Failed(Error),
    Coded(Box<Coded>),
}

struct Coded {
    /// Gives the picture if it is shown.
    task: Task<Option<Frame>>,
    header: Arc<FrameHeader>,
    /// What to go on from if the job fails.
    before: State,
}

struct Finished {
    result: Result<Option<Frame>, Error>,
    header: Option<Arc<FrameHeader>>,
}

impl Vp8Decoder {
    /// A decoder that uses only the caller's thread.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that works on up to `threads` frames at once, each on a thread
    /// of its own. 1 is the same as [`Self::new`].
    ///
    /// 0 means as many as keep every available processor busy.
    pub fn with_threads(threads: usize) -> Self {
        Vp8Decoder { workers: Workers::new(thread_count(threads)), ..Self::default() }
    }

    /// Decodes one frame and returns its picture, or `None` if it is not to be
    /// shown. Not to be mixed with [`Self::start`].
    ///
    /// An empty packet stands for a frame that was lost or left out on purpose,
    /// and has no picture.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Option<Frame>, Error> {
        self.start(packet);
        self.wait().unwrap_or(Ok(None))
    }

    /// Hands in one packet. Waits first if as many frames are being decoded as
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
    pub fn take_finished(&mut self) -> Option<Result<Option<Frame>, Error>> {
        while self.in_flight.front_mut().is_some_and(Packet::is_done) {
            self.finish_oldest();
        }
        self.next_result()
    }

    /// The same, but waits for it. `None` once every packet has given its result.
    pub fn wait(&mut self) -> Option<Result<Option<Frame>, Error>> {
        if self.finished.is_empty() {
            self.finish_oldest();
        }
        self.next_result()
    }

    /// The header of the frame that gave its result last, if it could be read.
    pub fn header(&self) -> Option<&FrameHeader> {
        self.header.as_deref()
    }

    fn next_result(&mut self) -> Option<Result<Option<Frame>, Error>> {
        let Finished { result, header } = self.finished.pop_front()?;
        self.header = header;
        Some(result)
    }

    /// Works out everything about a frame that its header and those before it
    /// say, and hands it to the workers.
    fn plan(&mut self, data: Arc<[u8]>) {
        let work = if data.is_empty() {
            Work::Nothing
        } else {
            self.plan_frame(&data).map_or_else(Work::Failed, |coded| Work::Coded(Box::new(coded)))
        };
        self.in_flight.push_back(Packet { data, work });
    }

    fn plan_frame(&mut self, data: &Arc<[u8]>) -> Result<Coded, Error> {
        if self.state.references.is_none() && !header::is_key_frame(data) {
            return Err(Error::Decode("a VP8 stream has to start with a key frame".into()));
        }
        let before = self.state.clone();
        let after = &mut self.state;
        let (header, modes) = FrameHeader::parse(data, &mut after.header)?;
        let modes = modes.pause();
        let layout = Layout::new(header.size.width, header.size.height);
        if self.buffers.layout != Some(layout) {
            // Buffers of another size would only take up memory.
            self.buffers.layout = Some(layout);
            self.buffers.bands = Arc::default();
            self.buffers.segments = Arc::default();
        }
        let (picture, samples) = Picture::new(layout, &self.buffers.bands);
        let picture = Arc::new(picture);
        if header.is_key {
            after.segments = None;
        }
        let old_segments = after.segments.clone().filter(|_| header.segmentation.enabled);
        let new_segments = header.segmentation.updates_map.then(|| {
            let blank = move |_| vec![0; layout.columns];
            let (map, writer) = Bands::new(layout.rows, Arc::clone(&self.buffers.segments), blank);
            after.segments = Some(map);
            writer
        });
        let references = after.references.clone().filter(|_| !header.is_key);
        after.references = Some(match &references {
            Some(references) => refreshed(references, &header, &picture),
            None => std::array::from_fn(|_| Arc::clone(&picture)),
        });
        let header = Arc::new(header);
        let job = PictureJob {
            data: Arc::clone(data),
            header: Arc::clone(&header),
            modes,
            layout,
            references,
            old_segments: old_segments.filter(|_| new_segments.is_none()),
            new_segments,
            samples,
        };
        let memories = Arc::clone(&self.buffers.memories);
        let task = self.workers.run(move |stop| {
            let mut memory = memories.take().unwrap_or_default();
            let frame = job.run(&mut memory, stop);
            memories.put(memory);
            frame
        });
        Ok(Coded { task, header, before })
    }

    /// Waits for the oldest packet in flight and puts its result into `finished`.
    fn finish_oldest(&mut self) {
        let Some(packet) = self.in_flight.pop_front() else {
            return;
        };
        let (result, header) = match packet.work {
            Work::Nothing => (Ok(None), None),
            Work::Failed(error) => (Err(error), None),
            Work::Coded(coded) => {
                let Coded { task, header, before } = *coded;
                let result = task.wait();
                if result.is_err() {
                    self.plan_again(before);
                }
                (result, Some(header))
            }
        };
        self.finished.push_back(Finished { result, header });
    }

    /// Plans everything in flight again, after a frame failed and left `state`
    /// behind.
    ///
    /// By the time a job fails, the frames after it have been planned as if it
    /// had not. This is rare, and it keeps the output the same for any number of
    /// threads.
    fn plan_again(&mut self, state: State) {
        self.state = state;
        let later: Vec<Packet> = self.in_flight.drain(..).collect();
        // All of them end before the first new one starts, so there are never
        // more pictures in memory than threads.
        for packet in &later {
            if let Work::Coded(coded) = &packet.work {
                coded.task.cancel();
            }
        }
        let mut data = Vec::with_capacity(later.len());
        for packet in later {
            if let Work::Coded(coded) = packet.work {
                let _ = coded.task.wait();
            }
            data.push(packet.data);
        }
        for data in data {
            self.plan(data);
        }
    }
}

impl Packet {
    /// Whether the result is there.
    fn is_done(&mut self) -> bool {
        match &mut self.work {
            Work::Nothing | Work::Failed(_) => true,
            Work::Coded(coded) => coded.task.is_done(),
        }
    }
}

/// The last frame, golden and altref after a frame (9.7).
///
/// If both of golden and altref should become the other one, altref does so first
/// and golden stays what it is. The RFC's text leaves the order open, and its
/// decoder does it like this.
fn refreshed([last, golden, altref]: &[Arc<Picture>; 3], header: &FrameHeader, new: &Arc<Picture>) -> [Arc<Picture>; 3] {
    let new_golden = |altref| match header.golden {
        Refresh::Keep => golden,
        Refresh::This => new,
        Refresh::Last => last,
        Refresh::Other => altref,
    };
    let (new_golden, new_altref) = match header.altref {
        Refresh::Keep => (new_golden(altref), altref),
        // The frame itself takes its places after the others.
        Refresh::This => (new_golden(altref), new),
        Refresh::Last => (new_golden(last), last),
        Refresh::Other => (new_golden(golden), golden),
    };
    [if header.refreshes_last { new } else { last }, new_golden, new_altref].map(Arc::clone)
}
