//! VP9 decoder for profile 0 (8-bit 4:2:0).
//!
//! Built from the VP9 Bitstream and Decoding Process Specification v0.6.
//! This module holds the frame-level process: superframes (Annex B), the
//! frame syntax with its probability loading, adaptation and saving (6.1,
//! 6.1.2, 7.1.2, 7.2), what is kept from frame to frame (7.2, 7.2.6), the
//! order of the decoding steps (8.1), the output process (8.9) and the
//! reference frame update (8.10).

pub mod bits;
mod filters;
pub mod frontend;
pub mod header;
pub mod inter;
pub mod intra;
mod job;
pub mod loop_filter;
pub mod mode_info;
pub mod modes;
pub mod mvpred;
pub mod parse;
pub mod picture;
pub mod probs;
mod reconstruct;
pub mod tables;
mod tiles;
pub mod transform;
#[cfg(test)]
mod transform_spec;
mod window;

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use crate::codec::frame_threads::{thread_count, Stash, Task, Workers};
use crate::media::Frame;
use crate::Error;
use header::{FrameHeader, HeaderOutcome, HeaderState};
use inter::Reference;
use job::{JobMemory, PictureJob};
use modes::{ModeMap, ModeRow};
use mvpred::{use_prev_frame_mvs, LastFrame};
use parse::tile_column;
use picture::{Band, Layout, Picture};
use probs::ProbContext;
use tiles::{default_context, Board, ContextWriter, SavedContext};
use window::FrameWriter;

/// One frame produced by [`Vp9Decoder::decode`].
#[derive(Debug)]
pub enum Vp9Frame {
    /// `show_frame` was 0: decoded, stored, not output.
    Hidden,
    /// A shown frame, or `show_existing_frame`. 8-bit 4:2:0, strides equal
    /// to the plane widths, pts 0.
    Shown(Frame),
    /// A shown frame followed by another shown frame in the same packet, as
    /// in a stream with several picture sizes per moment (spatial layers).
    /// libvpx outputs only the last shown frame of a packet, so a player
    /// drops this one.
    Superseded(Frame),
}

/// Splits a packet into its frames (Annex B). A packet whose last byte is
/// a superframe marker, with the same byte at the start of an index that
/// fits the packet, holds the frames the index lists; any other packet is
/// one frame.
pub fn split_superframe(packet: &[u8]) -> Result<Vec<&[u8]>, Error> {
    Ok(superframe(packet)?.into_iter().map(|place| &packet[place]).collect())
}

/// Where the frames of a packet are, see [`split_superframe`].
fn superframe(packet: &[u8]) -> Result<Vec<Range<usize>>, Error> {
    let Some(&marker) = packet.last() else {
        return Err(Error::Decode("empty VP9 packet".into()));
    };
    if marker & 0xe0 == 0xc0 {
        let frames = usize::from(marker & 7) + 1;
        let size_bytes = usize::from((marker >> 3) & 3) + 1;
        let index_size = 2 + frames * size_bytes;
        if index_size <= packet.len() && packet[packet.len() - index_size] == marker {
            let data_end = packet.len() - index_size;
            let index = &packet[data_end + 1..packet.len() - 1];
            let mut out = Vec::with_capacity(frames);
            let mut offset = 0usize;
            for sizes in index.chunks_exact(size_bytes) {
                // Each size is little-endian.
                let size = sizes
                    .iter()
                    .enumerate()
                    .fold(0usize, |size, (k, &byte)| size | (usize::from(byte) << (8 * k)));
                if size > data_end - offset {
                    return Err(Error::Decode(format!(
                        "VP9 superframe frame size {size} is past the end of the packet"
                    )));
                }
                out.push(offset..offset + size);
                offset += size;
            }
            return Ok(out);
        }
    }
    Ok(std::iter::once(0..packet.len()).collect())
}

/// Decodes VP9 frames of profile 0.
///
/// With [`Self::decode`] each packet gives its frames before the next one is
/// looked at. To decode several frames at once, make the decoder with
/// [`Self::with_threads`], hand the packets in with [`Self::start`], and
/// collect the same results in the same order with [`Self::take_finished`] and
/// [`Self::wait`]. [`frontend::Frontend`] does that for a player.
///
/// The headers, what they say about later frames, and the order of the output
/// are dealt with on the caller's thread, in decoding order. What is left of a
/// frame is a [`job::PictureJob`], which can run on another thread while the
/// next frame is looked at. See [`crate::codec::frame_threads`].
pub struct Vp9Decoder {
    state: State,
    buffers: Buffers,
    /// Packets being decoded, oldest first.
    ///
    /// Before `workers`, so that dropping the decoder cancels the jobs first
    /// and then only waits for threads that are about to end.
    in_flight: VecDeque<Packet>,
    workers: Workers,
    /// Where the jobs share their tile columns.
    board: Arc<Board>,
    /// The number of the next frame in decoding order. Frames that are planned
    /// again get new ones.
    next_number: u64,
    /// Results that were not asked for yet.
    finished: VecDeque<Finished>,
    /// Headers of the frames in the last result that was asked for.
    headers: Vec<FrameHeader>,
    /// Test hook: the job of the frame with this number panics.
    #[cfg(test)]
    panicking: Option<u64>,
    /// The same for its first tile column.
    #[cfg(test)]
    panicking_column: Option<u64>,
    /// Test hook: rows are parsed ahead although no picture is waited for.
    #[cfg(test)]
    parsing_ahead: bool,
}

/// What earlier frames leave behind for the ones after them. The samples, the
/// probabilities and the blocks may still be on their way.
#[derive(Clone)]
struct State {
    /// The eight reference slots (8.10).
    slots: [Option<Arc<Picture>>; 8],
    /// The four saved probability contexts.
    contexts: [SavedContext; 4],
    /// Loop filter deltas and segmentation values carried between frames.
    header_state: HeaderState,
    /// The blocks whose ids are PrevSegmentIds (8.1 step 3), or `None` when
    /// all of those are 0.
    segments: Option<ModeMap>,
    last: Option<Last>,
}

/// The last decoded frame, hidden or not.
#[derive(Clone)]
struct Last {
    /// Its size and kind.
    frame: LastFrame,
    /// Whether LastFrameType is KEY_FRAME.
    was_key: bool,
    /// PrevRefFrames and PrevMvs.
    modes: ModeMap,
}

/// Buffers of finished pictures, to be used again.
#[derive(Default)]
struct Buffers {
    bands: Arc<Stash<Band>>,
    modes: Arc<Stash<ModeRow>>,
    memories: Arc<Stash<JobMemory>>,
}

/// A packet that was handed in and has not given its result yet.
struct Packet {
    /// Kept in case it has to be planned again.
    data: Arc<[u8]>,
    frames: Vec<Planned>,
    /// Why the frames end here.
    error: Option<Error>,
}

enum Planned {
    /// `show_existing_frame`.
    Repeated(Arc<Picture>),
    Coded(Box<Coded>),
}

/// A frame that was handed to the workers.
struct Coded {
    /// Gives the frame if it is shown.
    task: Task<Option<Frame>>,
    header: Arc<FrameHeader>,
    /// What to go on from if the job fails.
    before: State,
}

/// The result of a packet, and the headers of its frames that were decoded.
struct Finished {
    result: Result<Vec<Vp9Frame>, Error>,
    headers: Vec<FrameHeader>,
}

impl Packet {
    /// Whether the result is there.
    fn is_done(&mut self) -> bool {
        self.frames.iter_mut().all(|frame| match frame {
            Planned::Repeated(_) => true,
            Planned::Coded(coded) => coded.task.is_done(),
        })
    }

    fn tasks(self) -> impl Iterator<Item = Task<Option<Frame>>> {
        self.frames.into_iter().filter_map(|frame| match frame {
            Planned::Repeated(_) => None,
            Planned::Coded(coded) => Some(coded.task),
        })
    }
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp9Decoder {
    /// A decoder that uses only the caller's thread.
    pub fn new() -> Self {
        Self::with_threads(1)
    }

    /// A decoder that works on up to `threads` frames at once, each on a
    /// thread of its own. 1 is the same as [`Self::new`].
    ///
    /// 0 means as many as keep every available processor busy.
    pub fn with_threads(threads: usize) -> Self {
        let default = default_context();
        Vp9Decoder {
            state: State {
                slots: Default::default(),
                contexts: std::array::from_fn(|_| Arc::clone(&default)),
                header_state: HeaderState::default(),
                segments: None,
                last: None,
            },
            buffers: Buffers::default(),
            in_flight: VecDeque::new(),
            workers: Workers::new(thread_count(threads)),
            board: Arc::default(),
            next_number: 0,
            finished: VecDeque::new(),
            headers: Vec::new(),
            #[cfg(test)]
            panicking: None,
            #[cfg(test)]
            panicking_column: None,
            #[cfg(test)]
            parsing_ahead: false,
        }
    }

    /// Decodes one packet (it may be a superframe). Returns every frame it
    /// produced, in order. Not to be mixed with [`Self::start`].
    ///
    /// Each frame changes the decoder's state only once it has decoded
    /// without error, so after an error the next call starts from the state
    /// the last good frame left.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<Vp9Frame>, Error> {
        self.start(packet);
        self.wait().unwrap_or(Ok(Vec::new()))
    }

    /// Hands in one packet. Waits first if as many frames are being decoded as
    /// there are threads, which bounds the memory.
    ///
    /// Each packet gives one result, an error included.
    pub fn start(&mut self, packet: &[u8]) {
        while self.in_flight.iter().map(|packet| packet.frames.len()).sum::<usize>() >= self.workers.at_once() {
            self.finish_oldest();
        }
        self.start_packet(packet.into());
    }

    /// The result of the oldest packet that has not given one, if it is there
    /// already.
    pub fn take_finished(&mut self) -> Option<Result<Vec<Vp9Frame>, Error>> {
        while self.in_flight.front_mut().is_some_and(Packet::is_done) {
            self.finish_oldest();
        }
        self.next_result()
    }

    /// The same, but waits for it. `None` once every packet has given its
    /// result.
    pub fn wait(&mut self) -> Option<Result<Vec<Vp9Frame>, Error>> {
        if self.finished.is_empty() {
            self.finish_oldest();
        }
        self.next_result()
    }

    fn next_result(&mut self) -> Option<Result<Vec<Vp9Frame>, Error>> {
        let Finished { result, headers } = self.finished.pop_front()?;
        self.headers = headers;
        Some(result)
    }

    /// The uncompressed headers of the frames that the last packet to give its
    /// result had, in order. After an error, of those before it.
    pub fn headers(&self) -> &[FrameHeader] {
        &self.headers
    }

    /// The probability context saved at `index` (0 to 3) by the packets handed
    /// in so far.
    pub fn saved_context(&self, index: usize) -> &ProbContext {
        self.state.contexts[index].wait(0)
    }

    fn start_packet(&mut self, data: Arc<[u8]>) {
        let mut packet = Packet { frames: Vec::new(), error: None, data };
        match superframe(&packet.data) {
            Ok(places) => {
                for place in places {
                    match self.plan(&packet.data, place) {
                        Ok(frame) => packet.frames.push(frame),
                        Err(error) => {
                            packet.error = Some(error);
                            break;
                        }
                    }
                }
            }
            Err(error) => packet.error = Some(error),
        }
        self.in_flight.push_back(packet);
    }

    /// Works out everything about the frame at `place` in a packet that its
    /// headers and those before it say, and hands it to the workers.
    fn plan(&mut self, packet: &Arc<[u8]>, place: Range<usize>) -> Result<Planned, Error> {
        let data = &packet[place.clone()];
        if data.is_empty() {
            return Err(Error::Decode("empty VP9 frame".into()));
        }
        let state = &self.state;
        let slot_sizes = std::array::from_fn(|i| state.slots[i].as_ref().map(|picture| picture.size()));
        match header::parse_uncompressed_header(data, &state.header_state, &slot_sizes)? {
            HeaderOutcome::ShowExisting(slot) => match &state.slots[usize::from(slot)] {
                Some(picture) => Ok(Planned::Repeated(Arc::clone(picture))),
                None => Err(Error::Decode(format!(
                    "VP9 show_existing_frame names empty slot {slot}"
                ))),
            },
            HeaderOutcome::Frame(header) => {
                let tiles_at = header.uncompressed_size + usize::from(header.header_size_in_bytes);
                if tiles_at > data.len() {
                    return Err(Error::Decode(format!(
                        "VP9 compressed header of {} bytes is past the end of the frame",
                        header.header_size_in_bytes
                    )));
                }
                Ok(self.plan_coded(packet, place, *header))
            }
        }
    }

    /// frame( sz ) (6.1) for anything but a repeated frame, and the steps of
    /// 8.1, as far as they do not need what is in the frame.
    fn plan_coded(&mut self, packet: &Arc<[u8]>, place: Range<usize>, header: FrameHeader) -> Planned {
        let header = Arc::new(header);
        let before = self.state.clone();
        let after = &mut self.state;
        // After setup_past_independence, save_probs stores the default
        // probabilities in all four contexts or in the coded one (6.2).
        if header.resets_state() {
            let default = default_context();
            if header.key_frame || header.error_resilient_mode || header.reset_frame_context == 3 {
                after.contexts = std::array::from_fn(|_| Arc::clone(&default));
            } else if header.reset_frame_context == 2 {
                after.contexts[usize::from(header.coded_frame_context_idx)] = default;
            }
        }
        // refresh_probs( ) (6.1.2) saves to where they were loaded from.
        let context = &mut after.contexts[usize::from(header.frame_context_idx)];
        let (loaded, saves_to) = if header.refresh_frame_context {
            let (saved, writer) = ContextWriter::new(&self.board);
            (std::mem::replace(context, saved), Some(writer))
        } else {
            (Arc::clone(context), None)
        };

        let size = (header.width, header.height);
        let mut references = Vec::new();
        if !header.frame_is_intra() {
            // The header parser has checked that the slots are in use.
            let slots = header.ref_frame_idx.iter().filter_map(|&slot| before.slots[usize::from(slot)].as_ref());
            references.extend(slots.map(|picture| Reference::new(Arc::clone(picture), size)));
        }
        // The segment ids of the last frame are 0 after a reset (7.2) and
        // after a change of size (7.2.6).
        let last = before.last.as_ref();
        let same_size = last.is_some_and(|last| (last.frame.width, last.frame.height) == size);
        if !same_size || header.resets_state() {
            after.segments = None;
        }
        let prev_segments = after.segments.clone();
        let prev_modes = last.filter(|last| use_prev_frame_mvs(&header, &last.frame)).map(|last| last.modes.clone());

        let columns = (0..1 << header.tile_cols_log2).map(|index| tile_column(&header, index));
        let (modes, mode_writers) = ModeMap::new(header.mi_rows() as usize, columns, &self.buffers.modes);
        let (picture, samples) = Picture::new(Layout::new(header.width, header.height), &self.buffers.bands);

        after.header_state = HeaderState {
            loop_filter: header.loop_filter.clone(),
            segmentation: header.segmentation.clone(),
        };
        if header.segmentation.enabled && header.segmentation.update_map {
            after.segments = Some(modes.clone());
        }
        after.last = Some(Last {
            frame: LastFrame {
                width: header.width,
                height: header.height,
                shown: header.show_frame,
                intra_only: header.intra_only,
            },
            was_key: header.key_frame,
            modes: modes.clone(),
        });
        let picture = Arc::new(picture);
        for (i, slot) in after.slots.iter_mut().enumerate() {
            if (header.refresh_frame_flags >> i) & 1 == 1 {
                *slot = Some(Arc::clone(&picture));
            }
        }

        let number = self.next_number;
        self.next_number += 1;
        let job = PictureJob {
            number,
            data: Arc::clone(packet),
            place,
            header: Arc::clone(&header),
            context: loaded,
            saves_to,
            last_was_key: last.is_some_and(|last| last.was_key),
            references,
            prev_modes,
            prev_segments,
            modes,
            mode_writers,
            samples,
            board: Arc::clone(&self.board),
            others_wait: self.workers.at_once() > 1,
            #[cfg(test)]
            column_panics: self.panicking_column == Some(number),
            #[cfg(test)]
            parses_ahead: self.parsing_ahead,
        };
        let memories = Arc::clone(&self.buffers.memories);
        #[cfg(test)]
        let panics = self.panicking == Some(number);
        let task = self.workers.run(move |stop| {
            let mut memory = memories.take().unwrap_or_default();
            let frame = job.run(&mut memory, stop);
            #[cfg(test)]
            assert!(!panics, "a test asked for this panic");
            memories.put(memory);
            frame
        });
        Planned::Coded(Box::new(Coded { task, header, before }))
    }

    /// Waits for the oldest packet in flight and puts its result into
    /// `finished`.
    fn finish_oldest(&mut self) {
        let Some(mut packet) = self.in_flight.pop_front() else {
            return;
        };
        let mut shown = Vec::with_capacity(packet.frames.len());
        let mut headers = Vec::new();
        let mut before = None;
        let mut error = packet.error.take();
        let mut frames = std::mem::take(&mut packet.frames).into_iter();
        for frame in &mut frames {
            match frame {
                // What it repeats comes before it, so all of it is there.
                Planned::Repeated(picture) => shown.push(Vp9Frame::Shown(output_frame(&picture))),
                Planned::Coded(coded) => match coded.task.wait() {
                    Ok(frame) => {
                        shown.push(frame.map_or(Vp9Frame::Hidden, Vp9Frame::Shown));
                        headers.push(Arc::unwrap_or_clone(coded.header));
                    }
                    Err(failure) => {
                        error = Some(failure);
                        before = Some(coded.before);
                        break;
                    }
                },
            }
        }
        packet.frames = frames.collect();
        mark_superseded(&mut shown);
        let result = error.map_or(Ok(shown), Err);
        self.finished.push_back(Finished { result, headers });
        if let Some(before) = before {
            self.plan_again(before, packet);
        }
    }

    /// Plans everything in flight again, after a frame failed and left `state`
    /// behind. `failed` is its packet, with the frames after it: they are given
    /// up.
    ///
    /// By the time a job fails, the frames after it have been planned as if it
    /// had not. This is rare, and it keeps the output the same for any number
    /// of threads.
    fn plan_again(&mut self, state: State, failed: Packet) {
        self.state = state;
        let mut later = Vec::with_capacity(self.in_flight.len());
        let mut tasks: Vec<_> = failed.tasks().collect();
        for packet in self.in_flight.drain(..) {
            later.push(Arc::clone(&packet.data));
            tasks.extend(packet.tasks());
        }
        // All of them end before the first new one starts, so there are never
        // more pictures in memory than threads.
        tasks.iter().for_each(Task::cancel);
        for task in tasks {
            let _ = task.wait();
        }
        for data in later {
            self.start_packet(data);
        }
    }
}

/// Turns every shown frame of a packet but the last into
/// [`Vp9Frame::Superseded`].
fn mark_superseded(frames: &mut [Vp9Frame]) {
    let mut later_shown = false;
    for frame in frames.iter_mut().rev() {
        if let Vp9Frame::Shown(_) = frame {
            if later_shown {
                if let Vp9Frame::Shown(shown) = std::mem::replace(frame, Vp9Frame::Hidden) {
                    *frame = Vp9Frame::Superseded(shown);
                }
            }
            later_shown = true;
        }
    }
}

/// The output process (8.9) for a picture that is shown again.
fn output_frame(picture: &Picture) -> Frame {
    let mut writer = FrameWriter::new(picture.layout);
    for row in 0..picture.layout.rows {
        writer.copy_band(picture.band(row), row);
    }
    writer.into_frame()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::ivf::IvfReader;
    use crate::demux::Demuxer;

    /// One picture in each packet, with probabilities, segment ids and vectors
    /// that depend on the picture before.
    const CLIP: &[u8] = include_bytes!("../../../tests/fixtures/vp9-aq-switch-176x144.ivf");

    /// Four tile columns, and probabilities that adapt in every picture.
    const TILES: &[u8] = include_bytes!("../../../tests/fixtures/vp9-tiles-1032x144.ivf");

    fn packets(file: &[u8]) -> Vec<Vec<u8>> {
        let mut reader = IvfReader::new(file).unwrap();
        std::iter::from_fn(|| reader.read_packet().unwrap()).map(|packet| packet.data.to_vec()).collect()
    }

    /// Runs `work` on a thread of its own, since a decoder that hangs would
    /// otherwise hang the test.
    fn in_time<R: Send + 'static>(work: impl FnOnce() -> R + Send + 'static) -> R {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || sender.send(work()));
        receiver.recv_timeout(std::time::Duration::from_secs(60)).expect("it hangs or panicked")
    }

    /// What each packet gives.
    fn results(mut decoder: Vp9Decoder, packets: &[Vec<u8>]) -> Vec<Result<String, String>> {
        let packets = packets.to_vec();
        let all = in_time(move || {
            let mut all = Vec::new();
            for packet in &packets {
                decoder.start(packet);
                all.extend(std::iter::from_fn(|| decoder.take_finished()));
            }
            all.extend(std::iter::from_fn(|| decoder.wait()));
            all
        });
        all.into_iter()
            .map(|result| result.map(|frames| format!("{frames:?}")).map_err(|error| error.to_string()))
            .collect()
    }

    /// A bug in the decoder must not hang whoever waits for its picture. It is
    /// an error like any other: the pictures after it are planned without it.
    #[test]
    fn a_panic_in_a_job_is_an_error_in_its_place() {
        let packets = packets(CLIP);
        let hit = 2;
        let good = results(Vp9Decoder::new(), &packets);
        let mut without = packets.clone();
        without.remove(hit);
        let mut want = results(Vp9Decoder::new(), &without);
        assert_ne!(want[hit..], good[hit + 1..], "nothing depends on that picture");
        want.insert(hit, Err("decode error: the decoder panicked: a test asked for this panic".into()));
        for threads in [2, 3, 8] {
            let mut decoder = Vp9Decoder::with_threads(threads);
            decoder.panicking = Some(hit as u64);
            assert!(results(decoder, &packets) == want, "{threads} threads");
        }
    }

    /// The same for a tile column. That can be on the thread of another picture,
    /// one that waits for the probabilities of this one.
    #[test]
    fn a_panic_in_a_tile_column_is_an_error_in_its_place() {
        let packets = packets(TILES);
        let hit = 2;
        let mut without = packets.clone();
        without.remove(hit);
        let want = results(Vp9Decoder::new(), &without);
        for threads in [2, 3, 8] {
            let mut decoder = Vp9Decoder::with_threads(threads);
            decoder.panicking_column = Some(hit as u64);
            let mut got = results(decoder, &packets);
            assert!(got.remove(hit).unwrap_err().contains("panic"));
            assert!(got == want, "{threads} threads");
        }
    }

    /// Which rows are parsed ahead depends on what the other threads are doing.
    /// Here it is all of them, on one thread.
    #[test]
    fn rows_parsed_ahead_give_the_same_pictures_and_errors() {
        for file in [CLIP, TILES] {
            let mut packets = packets(file);
            // Rows without damage come before the error.
            let last = packets.last_mut().unwrap();
            last.truncate(last.len() / 4 * 3);
            let want = results(Vp9Decoder::new(), &packets);
            let mut decoder = Vp9Decoder::new();
            decoder.parsing_ahead = true;
            assert!(results(decoder, &packets) == want);
            let (damaged, good) = want.split_last().unwrap();
            assert!(damaged.is_err() && good.iter().all(Result::is_ok));
        }
    }

    /// However long the stream, there are never more pictures in the works than
    /// threads, nor more buffers than those and the reference slots need.
    #[test]
    fn memory_is_bounded_by_threads_and_reference_slots() {
        for threads in [1, 2, 5] {
            let mut decoder = Vp9Decoder::with_threads(threads);
            // Every other time with damage, so that pictures end early.
            for round in 0..6 {
                for (index, mut packet) in packets(CLIP).into_iter().enumerate() {
                    if round % 2 == 1 && index % 3 == 1 {
                        packet.truncate(packet.len() - 20);
                    }
                    decoder.start(&packet);
                    assert!(decoder.in_flight.len() <= threads);
                    while decoder.take_finished().is_some() {}
                }
            }
            while decoder.wait().is_some() {}
            let Buffers { bands, modes, memories } = &decoder.buffers;
            let (bands, modes, memories) = (Arc::clone(bands), Arc::clone(modes), Arc::clone(memories));
            drop(decoder);
            // Now everything that was ever allocated is back. The clip has
            // three rows of superblocks. Every picture in flight can be one
            // more than the eight slots, or hold on to one that left them.
            let most = (8 + 2 * threads) * 3;
            assert!((1..=threads).contains(&memories.len()), "{}", memories.len());
            assert!((3..=most).contains(&bands.len()), "{} of {most}", bands.len());
            assert!((3..=most).contains(&modes.len()), "{} of {most}", modes.len());
        }
    }

    /// Jobs that fail or that nobody wants any more leave nothing missing:
    /// whoever waits gets all rows, blank if need be, and a context.
    #[test]
    fn a_failed_picture_is_published_to_its_end() {
        let mut packet = packets(CLIP).swap_remove(0);
        packet.truncate(packet.len() / 2);
        for cancelled in [false, true] {
            let mut decoder = Vp9Decoder::with_threads(2);
            decoder.start_packet(packet.as_slice().into());
            let state = decoder.state.clone();
            if cancelled {
                drop(decoder);
            } else {
                assert!(decoder.wait().unwrap().is_err());
            }
            in_time(move || {
                let picture = state.slots[0].as_ref().unwrap();
                let modes = &state.last.as_ref().unwrap().modes;
                for row in 0..picture.layout.rows {
                    picture.band(row);
                    assert_eq!(modes.parts(row).count(), 1);
                }
                state.contexts.iter().for_each(|context| _ = context.wait(0));
            });
        }
    }

    #[test]
    fn superframe_index_is_little_endian() {
        // Two frames of 3 and 258 bytes, two size bytes each.
        let mut packet = vec![1u8; 3];
        packet.extend(vec![2u8; 258]);
        let marker = 0xc0 | (1 << 3) | 1;
        packet.extend([marker, 3, 0, 2, 1, marker]);
        let frames = split_superframe(&packet).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], &[1, 1, 1]);
        assert_eq!(frames[1].len(), 258);
    }

    #[test]
    fn marker_without_a_fitting_index_is_one_frame() {
        let packet = [0x82, 0x49, 0xc1];
        assert_eq!(split_superframe(&packet).unwrap(), vec![&packet[..]]);
        // The index start byte does not match the marker.
        let packet = [0x82, 0x49, 0x00, 0x01, 0x01, 0xc1];
        assert_eq!(split_superframe(&packet).unwrap().len(), 1);
    }

    #[test]
    fn superframe_sizes_past_the_end_are_an_error() {
        let packet = [0u8, 0, 0xc0, 9, 0xc0];
        assert!(split_superframe(&packet).is_err());
    }
}
