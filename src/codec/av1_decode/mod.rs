//! AV1 decoder, from the AV1 Bitstream & Decoding Process Specification.
//!
//! It decodes every frame of the Main, High and Professional profiles, at 8,
//! 10 and 12 bits, but not the tile lists of large scale tile decoding.
//!
//! This file is the frame level: the reference slots (7.20, 7.21), which
//! picture is output (7.18), and the threads.
//!
//! # Several pictures at once
//!
//! Which pictures there are, what they refer to and which ones are shown
//! follows from the headers alone. So the caller's thread reads the headers,
//! keeps the slots and hands each picture to the worker threads as [`job`]s
//! that start while the ones before them still run. They wait for the parts of
//! other pictures they need (see [`picture`]).
//!
//! That a picture is damaged only comes out while its symbols are parsed, and
//! then everything after it has to go on from the slots as they were before
//! it. So every picture remembers that state ([`State`]) until then. When one
//! fails, the later ones are cancelled and their units are read again from
//! there.
//!
//! One thread takes the same way: each job then runs at once, and no unit is
//! read before the one before it is finished. So the number of threads can't
//! make a difference to what comes out, only to when.

pub mod bits;
mod byte_filters;
mod cdef;
mod cdf;
mod cdf_tables;
mod deblock;
mod filters;
mod finish;
mod frame;
mod grain;
mod grain_tables;
pub mod header;
mod inter;
mod inter_info;
mod inter_tables;
mod intra;
mod intrabc;
mod job;
mod lanes;
mod masks;
mod motion_field;
mod mvpred;
mod palette;
mod picture;
mod post_filter;
mod qm_tables;
mod quant_tables;
mod reconstruct;
mod records;
mod residual;
mod restoration;
mod sample;
mod scan;
pub mod sequence;
pub(crate) mod stream;
mod superres;
mod symbol;
mod tables;
#[cfg(test)]
mod testing;
mod tile;
mod tiles;
mod transform;
mod turns;
mod warp;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use crate::media::Colour;
use crate::Error;
use header::{FrameHeader, FrameType, HeaderOutcome, HeaderReader, NUM_REF_FRAMES};
use job::{Coded, Factory, Job, Running};
use picture::Picture;
use sequence::SequenceHeader;
use stream::{next_obu, Sink, StreamReader};

/// `MC_IDENTITY` (6.4.2).
const MC_IDENTITY: u8 = 0;

/// Which chroma samples a picture has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaFormat {
    /// Luma only.
    Monochrome,
    Yuv420,
    Yuv422,
    Yuv444,
}

/// The samples of a picture: Y, U and V. A monochrome picture has two empty
/// planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Planes {
    /// Of a picture with 8 bits a sample.
    Eight([Vec<u8>; 3]),
    /// Of one with 10 or 12, which are the low bits.
    Deep([Vec<u16>; 3]),
}

/// A decoded picture, with its film grain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Av1Frame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub format: ChromaFormat,
    pub colour: Colour,
    pub planes: Planes,
    /// Samples from one row to the next.
    pub strides: [usize; 3],
    /// The time handed in with the unit that shows the picture.
    pub pts: Duration,
}

/// Decodes AV1, one temporal unit at a time.
///
/// With threads, the pictures of a unit may come some calls of
/// [`Self::decode`] later, and [`Self::flush`] gives the last ones. Their
/// order and that of the errors between them is always the same.
pub struct Av1Decoder {
    reader: StreamReader,
    slots: Slots,
    film_grain: bool,
    /// Units that are being decoded, the oldest one first.
    ///
    /// Before `factory`, so that dropping the decoder cancels the jobs first
    /// and then only waits for threads that are about to end.
    units: VecDeque<Unit>,
    /// What finished units gave that the caller has not got yet.
    finished: VecDeque<Result<Vec<Av1Frame>, Error>>,
    factory: Factory,
}

impl Default for Av1Decoder {
    fn default() -> Self {
        Self::with_threads(1)
    }
}

/// The reference slots: what `FrameStore`, the saved CDFs and the saved
/// segment ids and motion vectors hold (7.20). What the headers need is in
/// [`header::RefSlot`].
type Slots = [Option<Arc<Picture>>; NUM_REF_FRAMES];

/// Everything that decoding a picture leaves behind for the next one.
struct State {
    seq: Arc<SequenceHeader>,
    headers: HeaderReader,
    slots: Slots,
}

/// A temporal unit that was handed in.
struct Unit {
    /// Kept in case it has to be read again, with [`Av1Decoder::film_grain`]
    /// as it was.
    data: Vec<u8>,
    film_grain: bool,
    pts: Duration,
    /// What it decodes and shows, in order.
    steps: Vec<Step>,
    /// Whether an error was found in reading it, after all steps.
    result: Result<(), Error>,
}

/// A picture that is decoded, shown or both.
struct Step {
    running: Running,
    /// The state to go back to if it fails, until it is known that it does
    /// not. It holds on to pictures that nothing else needs any more.
    before: Option<State>,
}

impl Av1Decoder {
    /// A decoder that uses only the caller's thread. Each unit gives its
    /// pictures at once.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that keeps up to `threads` processors busy with several
    /// pictures at once. 1 is the same as [`Self::new`], and 0 stands for all
    /// processors there are.
    pub fn with_threads(threads: usize) -> Self {
        Av1Decoder {
            reader: StreamReader::default(),
            slots: Slots::default(),
            film_grain: true,
            units: VecDeque::new(),
            finished: VecDeque::new(),
            factory: Factory::new(threads),
        }
    }

    /// A decoder that starts with the sequence header of an `av1C` box or a
    /// Matroska `CodecPrivate`, which may also hold none.
    pub fn with_config(av1c: &[u8]) -> Result<Self, Error> {
        let mut decoder = Self::default();
        decoder.configure(av1c)?;
        Ok(decoder)
    }

    /// Takes the sequence header from an `av1C` box, as [`Self::with_config`]
    /// does, before the first unit.
    pub fn configure(&mut self, av1c: &[u8]) -> Result<(), Error> {
        let Some((&[marker, _, _, _], mut obus)) = av1c.split_first_chunk() else {
            return tile::err("AV1 configuration is shorter than four bytes");
        };
        if marker != 0x81 {
            return tile::err(format!("AV1 configuration starts with {marker:#04x}, not 0x81"));
        }
        while !obus.is_empty() {
            let obu = next_obu(&mut obus)?;
            if obu.obu_type == stream::OBU_SEQUENCE_HEADER {
                self.reader.seq = Some(Arc::new(SequenceHeader::parse(obu.payload)?));
            }
        }
        Ok(())
    }

    /// Whether pictures get their film grain, which is on from the start.
    pub fn set_film_grain(&mut self, on: bool) {
        self.film_grain = on;
    }

    /// Decodes a temporal unit: an IVF frame, or a sample of an MP4 or
    /// Matroska file. Gives the picture it shows, if it shows one. With
    /// threads, this gives what earlier units show instead, or their error.
    ///
    /// After an error, decoding can go on with the next unit: it starts from
    /// what the last frame without an error left. Of a unit with an error no
    /// picture is given.
    pub fn decode(&mut self, temporal_unit: &[u8]) -> Result<Vec<Av1Frame>, Error> {
        self.decode_packet(temporal_unit, Duration::ZERO)
    }

    /// The same as [`Self::decode`] for a unit with a time, which its pictures
    /// keep however late they come.
    pub fn decode_packet(
        &mut self,
        temporal_unit: &[u8],
        pts: Duration,
    ) -> Result<Vec<Av1Frame>, Error> {
        self.start(temporal_unit.to_vec(), self.film_grain, pts);
        for step in self.units.iter_mut().flat_map(|unit| &mut unit.steps) {
            if step.running.is_sound() {
                step.before = None;
            }
        }
        // Every picture that is being worked on takes memory, and so does one
        // that is done but comes after others that are not.
        let at_once = self.factory.at_once();
        while self.unfinished() > at_once
            || self.steps_left() > at_once + at_once / 2
            || self.is_oldest_done()
        {
            self.finish_oldest();
        }
        self.take_finished()
    }

    /// Gives what is left after the last unit. Call it until it gives no
    /// picture any more. An error can come between two pictures here too.
    pub fn flush(&mut self) -> Result<Vec<Av1Frame>, Error> {
        loop {
            let frames = self.take_finished()?;
            if !frames.is_empty() || self.units.is_empty() {
                return Ok(frames);
            }
            self.finish_oldest();
        }
    }

    /// The pictures of all finished units up to the first with an error, or
    /// that error.
    fn take_finished(&mut self) -> Result<Vec<Av1Frame>, Error> {
        let mut frames = Vec::new();
        while let Some(result) = self.finished.pop_front() {
            match result {
                Ok(more) => frames.extend(more),
                Err(error) if frames.is_empty() => return Err(error),
                Err(error) => {
                    self.finished.push_front(Err(error));
                    break;
                }
            }
        }
        Ok(frames)
    }

    /// How many pictures are being decoded.
    fn unfinished(&mut self) -> usize {
        let steps = self.units.iter_mut().flat_map(|unit| &mut unit.steps);
        steps.map(|step| usize::from(!step.running.is_done())).sum()
    }

    /// How many pictures there are that were not output, whether they are
    /// decoded or not.
    fn steps_left(&self) -> usize {
        // A unit without any is one too, so that they can't pile up.
        self.units.iter().map(|unit| unit.steps.len().max(1)).sum()
    }

    fn is_oldest_done(&mut self) -> bool {
        self.units
            .front_mut()
            .is_some_and(|unit| unit.steps.iter_mut().all(|step| step.running.is_done()))
    }

    /// Reads a unit and starts what is in it.
    fn start(&mut self, data: Vec<u8>, film_grain: bool, pts: Duration) {
        let mut reading = Reading {
            slots: &mut self.slots,
            factory: &self.factory,
            film_grain,
            planned: Vec::new(),
            current: None,
            shown: None,
        };
        let result = self.reader.read(&data, &mut reading);
        reading.output();
        let mut steps = Vec::new();
        for Planned { work, output, before } in reading.planned {
            let running = match work {
                Work::Decode(job) => self.factory.decode(Job { output, ..*job }),
                Work::Show(picture) => self.factory.show(picture, output),
            };
            steps.push(Step { before: (!running.is_sound()).then_some(before), running });
        }
        self.units.push_back(Unit { data, film_grain, pts, steps, result });
    }

    /// Waits for the oldest unit. If one of its pictures fails, everything
    /// after that starts again from the state before it.
    fn finish_oldest(&mut self) {
        let Some(unit) = self.units.pop_front() else { return };
        let mut frames = Vec::new();
        for Step { running, before } in unit.steps {
            match running.wait() {
                Ok(frame) => {
                    frames.extend(frame.map(|frame| Av1Frame { pts: unit.pts, ..frame }));
                }
                Err(error) => {
                    self.finished.push_back(Err(error));
                    // Without it a thread of ours has failed, not the picture.
                    let Some(before) = before else { return };
                    self.reader.seq = Some(before.seq);
                    self.reader.headers = before.headers;
                    self.slots = before.slots;
                    // Dropping the tasks cancels them.
                    for unit in std::mem::take(&mut self.units) {
                        self.start(unit.data, unit.film_grain, unit.pts);
                    }
                    return;
                }
            }
        }
        self.finished.push_back(unit.result.map(|()| frames));
    }
}

/// The reading of one temporal unit: what it plans to do.
struct Reading<'a> {
    slots: &'a mut Slots,
    factory: &'a Factory,
    film_grain: bool,
    planned: Vec<Planned>,
    current: Option<Current>,
    /// Which of `planned` shows the picture to output, with its `spatial_id`.
    shown: Option<(u32, usize)>,
}

/// A step before it starts.
struct Planned {
    work: Work,
    /// Whether to output the picture, and whether with film grain.
    output: Option<bool>,
    before: State,
}

enum Work {
    Decode(Box<Job>),
    Show(Arc<Picture>),
}

/// The frame whose tiles are being read.
struct Current {
    job: Box<Job>,
    spatial_id: u32,
}

impl Reading<'_> {
    /// Outputs the picture of the highest spatial layer (7.18).
    fn output(&mut self) {
        if let Some((_, step)) = self.shown.take() {
            self.planned[step].output = Some(self.film_grain);
        }
    }

    /// The step planned last shows a picture.
    fn show(&mut self, spatial_id: u32) {
        if self.shown.is_none_or(|(id, _)| spatial_id >= id) {
            self.shown = Some((spatial_id, self.planned.len() - 1));
        }
    }

    fn picture(&self, slot: usize) -> Result<Arc<Picture>, Error> {
        match &self.slots[slot] {
            Some(picture) => Ok(picture.clone()),
            None => tile::err(format!("AV1 reference slot {slot} is empty")),
        }
    }

    /// Puts a picture into the slots whose bit in `flags` is 1 (7.20).
    fn store(&mut self, flags: u8, picture: &Arc<Picture>) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if flags >> i & 1 == 1 {
                *slot = Some(picture.clone());
            }
        }
    }
}

impl Sink for Reading<'_> {
    fn temporal_unit(&mut self) {
        self.output();
    }

    fn show_existing(
        &mut self,
        seq: &Arc<SequenceHeader>,
        slot: usize,
        frame_type: FrameType,
        spatial_id: u32,
        before: HeaderReader,
    ) -> Result<(), Error> {
        let picture = self.picture(slot)?;
        let before = State { seq: seq.clone(), headers: before, slots: self.slots.clone() };
        if frame_type == FrameType::Key {
            // Loading (7.21) and then updating every slot (7.20).
            self.store(0xff, &picture);
        }
        self.planned.push(Planned { work: Work::Show(picture), output: None, before });
        self.show(spatial_id);
        Ok(())
    }

    fn frame(
        &mut self,
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        spatial_id: u32,
    ) -> Result<(), Error> {
        let primary = match header.primary_ref_frame {
            Some(primary) => Some(self.picture(header.ref_frame_idx[primary])?),
            None => None,
        };
        let mut references = Vec::new();
        if !header.frame_type.is_intra() {
            for &slot in &header.ref_frame_idx {
                let picture = self.picture(slot)?;
                if !picture.has_format_of(seq) {
                    return tile::err("AV1 reference has another sample format");
                }
                references.push(picture);
            }
        }
        let (picture, writers) = self.factory.picture(seq, header);
        let picture = Arc::new(picture);
        let coded = Coded { picture, primary, references, tiles: Vec::new() };
        let job = Job { coded, writers, output: None };
        self.current = Some(Current { job: Box::new(job), spatial_id });
        Ok(())
    }

    fn tile(&mut self, _: usize, data: &[u8]) -> Result<(), Error> {
        let Some(Current { job, .. }) = &mut self.current else {
            return tile::err("AV1 tile without a frame");
        };
        job.coded.tiles.push(data.to_vec());
        Ok(())
    }

    fn frame_end(&mut self, before: HeaderReader) -> Result<(), Error> {
        let Some(Current { job, spatial_id }) = self.current.take() else {
            return tile::err("AV1 frame ends before it starts");
        };
        let picture = job.coded.picture.clone();
        let seq = picture.seq.clone();
        let before = State { seq, headers: before, slots: self.slots.clone() };
        self.store(picture.header.refresh_frame_flags, &picture);
        self.planned.push(Planned { work: Work::Decode(job), output: None, before });
        if picture.header.show_frame {
            self.show(spatial_id);
        }
        Ok(())
    }
}

/// Reads the headers of a stream without decoding a picture.
#[derive(Default)]
pub struct HeaderWalker {
    reader: StreamReader,
}

/// Collects headers.
#[derive(Default)]
struct HeaderSink(Vec<HeaderOutcome>);

impl Sink for HeaderSink {
    fn show_existing(
        &mut self,
        _: &Arc<SequenceHeader>,
        slot: usize,
        frame_type: FrameType,
        _: u32,
        _: HeaderReader,
    ) -> Result<(), Error> {
        self.0.push(HeaderOutcome::ShowExisting { slot, frame_type });
        Ok(())
    }

    fn frame(
        &mut self,
        _: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        _: u32,
    ) -> Result<(), Error> {
        self.0.push(HeaderOutcome::Frame(header.clone()));
        Ok(())
    }

    fn tile(&mut self, _: usize, _: &[u8]) -> Result<(), Error> {
        Ok(())
    }

    fn frame_end(&mut self, _: HeaderReader) -> Result<(), Error> {
        Ok(())
    }
}

impl HeaderWalker {
    pub fn new() -> Self {
        Self::default()
    }

    /// The sequence header in force.
    pub fn sequence(&self) -> Option<&SequenceHeader> {
        self.reader.seq.as_deref()
    }

    /// The frame headers of one temporal unit.
    pub fn read(&mut self, temporal_unit: &[u8]) -> Result<Vec<HeaderOutcome>, Error> {
        let mut sink = HeaderSink::default();
        self.reader.read(temporal_unit, &mut sink)?;
        Ok(sink.0)
    }
}

#[cfg(test)]
mod tests {
    use super::bits::BitReader;
    use super::header::HeaderReader;
    use super::*;

    /// The bits of `data`, first bit first.
    fn to_bits(data: &[u8]) -> Vec<bool> {
        data.iter().flat_map(|byte| (0..8).rev().map(move |i| byte >> i & 1 == 1)).collect()
    }

    fn to_bytes(bits: &[bool]) -> Vec<u8> {
        let mut bits = bits.to_vec();
        bits.resize(bits.len().next_multiple_of(8), false);
        let byte = |bits: &[bool; 8]| bits.iter().fold(0, |x, &bit| x << 1 | u8::from(bit));
        bits.as_chunks().0.iter().map(byte).collect()
    }

    /// An OBU with a size of up to 14 bits.
    fn obu(obu_type: u32, payload: &[u8]) -> Vec<u8> {
        let size = payload.len();
        let mut out = vec![(obu_type << 3) as u8 | 2, (size & 127) as u8 | 128, (size >> 7) as u8];
        out.extend_from_slice(payload);
        out
    }

    /// A temporal unit whose shown key frame becomes a hidden one that may
    /// be shown later and that only goes into the slots of `refresh`.
    fn hidden(unit: &[u8], refresh: u8) -> Vec<u8> {
        let mut seq = None;
        let mut out = Vec::new();
        let mut rest = unit;
        while !rest.is_empty() {
            let part = next_obu(&mut rest).unwrap();
            if part.obu_type == stream::OBU_SEQUENCE_HEADER {
                seq = Some(SequenceHeader::parse(part.payload).unwrap());
            }
            // Frame OBUs only: this is how libaom writes a frame.
            if part.obu_type != 6 {
                out.extend(obu(part.obu_type, part.payload));
                continue;
            }
            let seq = seq.as_ref().unwrap();
            let r = &mut BitReader::new(part.payload);
            HeaderReader::default().read(r, seq, (0, 0)).unwrap();
            let header_bits = part.payload.len() * 8 - r.bits_left();
            let tiles = &part.payload[header_bits.div_ceil(8)..];
            let mut bits = to_bits(part.payload);
            bits.truncate(header_bits);
            // show_existing_frame 0, frame_type 0, show_frame 1.
            assert_eq!(bits[..4], [false, false, false, true]);
            // disable_cdf_update, allow_screen_content_tools with
            // force_integer_mv when it is 1, frame_size_override_flag and
            // order_hint are the same in both kinds of frames.
            let screen_content = usize::from(bits[5]);
            let after_hint = 4 + 3 + screen_content + seq.order_hint_bits as usize;
            bits.splice(after_hint..after_hint, to_bits(&[refresh]));
            // show_frame 0, showable_frame 1, error_resilient_mode 0.
            bits.splice(3..4, [false, true, false]);
            let mut payload = to_bytes(&bits);
            payload.extend_from_slice(tiles);
            out.extend(obu(6, &payload));
        }
        out
    }

    /// A temporal unit that shows the frame in `slot`.
    fn show(slot: u8) -> Vec<u8> {
        [obu(2, &[]), obu(3, &[0x88 | slot << 4])].concat()
    }

    #[test]
    fn a_hidden_key_frame_is_shown_later_and_fills_every_slot_then() {
        let unit = testing::units(testing::GRAIN)[0];
        let expected = Av1Decoder::new().decode(unit).unwrap();
        let mut decoder = Av1Decoder::new();
        assert_eq!(decoder.decode(&hidden(unit, 0b1000)).unwrap(), []);
        let filled = |decoder: &Av1Decoder| {
            let pictures = decoder.slots.each_ref().map(Option::is_some);
            let headers = decoder.reader.headers.slots.each_ref().map(|slot| slot.header.is_some());
            assert_eq!(pictures, headers);
            pictures.iter().filter(|full| **full).count()
        };
        assert_eq!(filled(&decoder), 1);
        assert!(decoder.decode(&show(2)).is_err(), "slot 2 is empty");
        // The grain is not in the slot: it would be there twice otherwise.
        assert_eq!(decoder.decode(&show(3)).unwrap(), expected);
        assert_eq!(filled(&decoder), 8);
        assert_eq!(decoder.decode(&show(6)).unwrap(), expected);
        decoder.set_film_grain(false);
        let plain = decoder.decode(&show(6)).unwrap();
        assert_ne!(plain[0].planes, expected[0].planes);
        let picture = decoder.slots[0].as_ref().unwrap();
        assert_eq!(picture.output(false).planes, plain[0].planes);
    }

    #[test]
    fn a_shown_key_frame_may_not_be_shown_again() {
        let mut decoder = Av1Decoder::new();
        decoder.decode(testing::units(testing::DEFAULT)[0]).unwrap();
        assert!(decoder.decode(&show(0)).is_err());
    }

    #[test]
    fn a_configuration_gives_the_sequence_header() {
        let unit = testing::units(testing::DEFAULT)[0];
        let mut rest = unit;
        // The temporal delimiter, the sequence header, then the frame.
        next_obu(&mut rest).unwrap();
        let with_sequence = rest;
        let sequence = next_obu(&mut rest).unwrap();
        assert_eq!(sequence.obu_type, stream::OBU_SEQUENCE_HEADER);
        let sequence = &with_sequence[..with_sequence.len() - rest.len()];
        let expected = Av1Decoder::new().decode(unit).unwrap();
        assert!(Av1Decoder::new().decode(rest).is_err(), "there is no sequence header");
        let config = [&[0x81, 0, 0x0c, 0][..], sequence].concat();
        let mut decoder = Av1Decoder::with_config(&config).unwrap();
        assert_eq!(decoder.decode(rest).unwrap(), expected);
        // The part after the four bytes may be missing.
        let mut decoder = Av1Decoder::with_config(&config[..4]).unwrap();
        assert_eq!(decoder.decode(unit).unwrap(), expected);
        assert!(Av1Decoder::with_config(&config[..3]).is_err());
        assert!(Av1Decoder::with_config(&[0x01, 0, 0x0c, 0]).is_err());
        assert!(Av1Decoder::with_config(&config[..8]).is_err());
    }
}
