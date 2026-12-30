//! Packets in, frames out in the order they are shown.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use super::header::{read_group, read_object, start, Layer, Maker, PictureHeader, PictureKind, Quirks};
use super::job::PictureJob;
use super::macroblock::Times;
use super::picture::{Band, Layout, Lines, Stored};
use crate::codec::frame_threads::{thread_count, Stash, Task, Workers};
use crate::codec::h264::scan::Scan;
use crate::codec::mpeg2::units::units;
use crate::media::{Colour, Decoder, Frame, Packet};
use crate::Error;

/// Rows of macroblocks that are handed over at once when several pictures are
/// decoded at the same time. With one thread it is the whole picture.
const ROWS_PER_BAND: usize = 2;

/// A decoded frame and how it is meant to be shown.
#[derive(Debug, Clone)]
pub struct Shown {
    pub frame: Frame,
    pub scan: Scan,
    pub kind: PictureKind,
}

/// Decodes MPEG-4 Part 2 video one packet at a time.
///
/// A packet is a picture with the headers in front of it, or several: AVI files
/// often have a B picture in one packet with the picture after it, and then a
/// packet with nothing in its place.
///
/// [`Self::new`] decodes on the caller's thread. [`Self::with_threads`] decodes
/// several pictures at once and returns the same frames, only later.
#[derive(Default)]
pub struct Frontend {
    layer: Option<Arc<Layer>>,
    /// The version that a layer has if it does not say.
    version: u32,
    colour: Colour,
    maker: Maker,
    clock: Clock,
    /// The last two pictures others are predicted from, the newer one last.
    references: [Option<Reference>; 2],
    /// The newer one of them, until its turn to be shown.
    held: Option<Waiting>,
    /// Whether a B picture came although the header says that there are none.
    has_delay: bool,
    /// How far the first B picture is from the picture before it, which counts
    /// as the length of a frame.
    frame_ticks: Option<i64>,
    /// Frames in the order they are shown, some of them not decoded yet.
    in_flight: VecDeque<Waiting>,
    ready: VecDeque<Result<Shown, Error>>,
    stash: Arc<Stash<Band>>,
    workers: Workers,
}

/// A picture that is not out yet, with the time it is shown at.
struct Waiting {
    pts: Duration,
    task: Task<Shown>,
}

#[derive(Clone)]
struct Reference {
    picture: Stored,
    time: i64,
}

/// The time of a picture as the stream counts it, in ticks.
#[derive(Debug, Default)]
pub(super) struct Clock {
    /// The whole seconds that the last two pictures others are predicted from
    /// have set.
    seconds: [i64; 2],
    /// The last picture with a short header, which has a number of 8 bits.
    number: i64,
}

impl Clock {
    pub(super) fn time(&mut self, header: &PictureHeader, layer: &Layer) -> i64 {
        let ticks = i64::from(header.ticks);
        if layer.is_short {
            self.number += (ticks - self.number) & 0xff;
            return self.number * 1001;
        }
        let more = i64::from(header.seconds);
        let seconds = if header.kind == PictureKind::Bidirectional {
            self.seconds[0] + more
        } else {
            self.seconds = [self.seconds[1], self.seconds[1] + more];
            self.seconds[1]
        };
        seconds * i64::from(layer.ticks) + ticks
    }
}

impl Frontend {
    /// A decoder that uses only the caller's thread.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that works on up to `threads` pictures at once, each on a
    /// thread of its own. 1 is the same as [`Self::new`], and 0 means as many
    /// as keep every available processor busy.
    ///
    /// The frames are the same as with one thread and in the same order, but
    /// they may come out of a later call.
    pub fn with_threads(threads: usize) -> Self {
        Self { workers: Workers::new(thread_count(threads)), ..Self::default() }
    }

    /// The last header of the stream.
    pub fn layer(&self) -> Option<&Layer> {
        self.layer.as_deref()
    }

    pub fn colour(&self) -> Colour {
        self.colour
    }

    /// The program that made the stream, if it says so.
    pub fn maker(&self) -> Maker {
        self.maker
    }

    /// Reads the headers that a container keeps apart from the packets.
    pub fn configure(&mut self, headers: &[u8]) {
        for unit in units(headers) {
            self.take_header(unit.code, &headers[unit.start..unit.end]);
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
        if let Some((header, layer)) = PictureHeader::read_short(&data) {
            if self.layer.as_deref() != Some(&layer) {
                self.set_layer(layer);
            }
            self.start_picture(header, &data, 0..data.len(), pts, &mut None)?;
        } else {
            let mut first = None;
            for unit in units(packet) {
                let range = unit.start..unit.end;
                if unit.code != start::PICTURE {
                    self.take_header(unit.code, &data[range]);
                    continue;
                }
                let quirks = Quirks::of(self.maker);
                let layer = self.layer.as_ref();
                let header = layer.and_then(|layer| PictureHeader::read(&data[range.clone()], layer, quirks));
                if let Some(header) = header {
                    self.start_picture(header, &data, range, pts, &mut first)?;
                }
            }
        }
        while self.in_flight.front_mut().is_some_and(|waiting| waiting.task.is_done())
            || self.in_flight.len() > self.workers.at_once()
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

    fn show_everything(&mut self) {
        self.in_flight.extend(self.held.take());
        self.references = [None, None];
    }

    fn finish_oldest(&mut self) {
        if let Some(Waiting { pts, task }) = self.in_flight.pop_front() {
            self.ready.push_back(task.wait().map(|mut shown| {
                shown.frame.pts = pts;
                shown
            }));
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

    /// Takes everything but pictures.
    fn take_header(&mut self, code: u8, data: &[u8]) {
        match code {
            start::OBJECT => (self.version, self.colour) = read_object(data),
            start::FIRST_LAYER..=start::LAST_LAYER => {
                if let Some(layer) = Layer::read(data, self.version.max(1)) {
                    self.set_layer(layer);
                }
            }
            start::USER_DATA => self.maker = Maker::read(data).unwrap_or(self.maker),
            start::GROUP => {
                if let Some(seconds) = read_group(data) {
                    self.clock.seconds[1] = i64::from(seconds);
                }
            }
            _ => {}
        }
    }

    fn set_layer(&mut self, layer: Layer) {
        match &self.layer {
            Some(old) if **old == layer => return,
            Some(old) if !old.has_size_of(&layer) => self.show_everything(),
            _ => {}
        }
        self.layer = Some(Arc::new(layer));
    }

    /// Hands in a picture. Those that cannot be decoded because the stream
    /// begins in the middle are left out. `first` is the time of the first
    /// picture in the packet, as the stream counts it.
    fn start_picture(
        &mut self,
        header: PictureHeader,
        data: &Arc<[u8]>,
        range: std::ops::Range<usize>,
        pts: Duration,
        first: &mut Option<i64>,
    ) -> Result<(), Error> {
        let Some(layer) = self.layer.clone() else { return Ok(()) };
        if let Some(what) = layer.unsupported {
            return Err(Error::Decode(format!("MPEG-4 Part 2 video with {what} is not supported")));
        }
        let time = self.clock.time(&header, &layer);
        if !header.is_coded {
            // Nothing has changed, so there is no new frame.
            return Ok(());
        }
        let after = time - *first.get_or_insert(time);
        let pts = pts + Duration::from_secs_f64(after.max(0) as f64 / f64::from(layer.ticks));

        let is_b = header.kind == PictureKind::Bidirectional;
        let [older, newer] = &self.references;
        let picture = |reference: &Option<Reference>| {
            reference.as_ref().map(|reference| reference.picture.clone())
        };
        let mut times = Times::default();
        let sides = match (header.kind, older, newer) {
            (PictureKind::Bidirectional, Some(before), Some(after)) => {
                let frame = *self.frame_ticks.get_or_insert((time - before.time).max(1));
                times = Times::new(before.time, time, after.time, frame);
                [picture(older), picture(newer)]
            }
            (PictureKind::Intra, ..) => [picture(newer), None],
            (PictureKind::Predicted | PictureKind::Sprite, _, Some(_)) => [picture(newer), None],
            _ => return Ok(()),
        };
        let quirks = Quirks::of(self.maker);
        let layout = Layout::of(&layer, quirks);
        // Without a picture before it, what is missing is filled in when all the
        // rest is there.
        let is_in_bands = self.workers.at_once() > 1 && sides[0].is_some();
        let rows_per_band = if is_in_bands { ROWS_PER_BAND } else { layout.rows };
        let (target, writer) = Stored::new(layout, rows_per_band, &self.stash);
        let kind = header.kind;
        let scan = match (layer.is_interlaced, header.top_field_first) {
            (false, _) => Scan::Progressive,
            (true, true) => Scan::TopFieldFirst,
            (true, false) => Scan::BottomFieldFirst,
        };
        let job = PictureJob {
            header,
            layer,
            quirks,
            layout,
            data: Arc::clone(data),
            range,
            sides,
            times,
            target: target.clone(),
            writer,
        };
        let decoded = target.clone();
        let task = self.workers.run(move |stop| {
            let missing = job.run(stop)?;
            Ok(Shown { frame: copy_out(&decoded, missing), scan, kind })
        });
        self.take_picture(Reference { picture: target, time }, Waiting { pts, task }, is_b);
        Ok(())
    }

    /// Puts a frame in the order of showing: a B picture is shown before the
    /// one that was sent before it, any other after that.
    ///
    /// Files that were made of AVI files without a thought to that have times in
    /// the order of sending. Then the two pictures swap theirs.
    fn take_picture(&mut self, picture: Reference, mut new: Waiting, is_b: bool) {
        if is_b {
            self.has_delay = true;
            if let Some(ahead) = self.held.as_mut().filter(|ahead| ahead.pts < new.pts) {
                std::mem::swap(&mut ahead.pts, &mut new.pts);
            }
            self.in_flight.push_back(new);
            return;
        }
        self.in_flight.extend(self.held.take());
        self.references.rotate_left(1);
        self.references[1] = Some(picture);
        let is_low = self.layer.as_ref().is_some_and(|layer| layer.low_delay == Some(true));
        if is_low && !self.has_delay {
            self.in_flight.push_back(new);
        } else {
            self.held = Some(new);
        }
    }
}

/// Copies the part of a picture that is shown.
fn copy_out(picture: &Stored, missing: u32) -> Frame {
    let (width, height) = (picture.layout.width, picture.layout.height);
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let lines = Lines::all(picture);
    let plane = |plane: usize, width: usize, height: usize| {
        let mut out = Vec::with_capacity(width * height);
        for line in 0..height {
            out.extend_from_slice(&lines.line(plane, line)[..width]);
        }
        out
    };
    Frame {
        pts: Duration::ZERO,
        width: width as u32,
        height: height as u32,
        planes: [
            plane(0, width, height),
            plane(1, chroma_width, chroma_height),
            plane(2, chroma_width, chroma_height),
        ],
        strides: [width, chroma_width, chroma_width],
        concealed_macroblocks: missing,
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
