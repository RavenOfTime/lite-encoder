//! Packets in, pictures out.
//!
//! Every slice is a job of its own, and so is putting the slices of a picture
//! together. A slice goes on with what the same slice of the picture before
//! learned, so its job waits for that one; the jobs start in order, and none
//! waits for one that comes later ([`frame_threads`](crate::codec::frame_threads)).

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;

use super::config::Config;
use super::crc::crc;
use super::planar::{AnyPicture, Form, Planar};
use super::range::RangeDecoder;
use super::slice::{copy_area, read_samples, Area, Header, Learned, Samples};
use crate::codec::frame_threads::{BandWriter, Bands, Stash, Task, Workers};
use crate::codec::jpeg::YuvKind;
use crate::media::{Decoder, Frame, Packet};
use crate::Error;

/// A slice as it is once its job is done.
#[derive(Debug, Default)]
struct Finished {
    samples: Samples,
    /// Whether they are what was coded, and not those of an earlier picture.
    is_good: bool,
    /// For the next picture, which takes it. None if the slice was damaged.
    learned: Mutex<Option<Learned>>,
}

type Cell = Arc<Bands<Finished>>;

/// Larger pictures are taken as damage. This is 16384 by 16384.
const MOST_PIXELS: u64 = 1 << 28;

/// The slices of a picture. Together they have all of its samples.
#[derive(Debug, Clone)]
struct Slices {
    config: Arc<Config>,
    cells: Vec<(Option<Header>, Cell)>,
}

impl Slices {
    /// The slice at the same place in the raster.
    fn at(&self, header: &Header) -> Option<&Cell> {
        let same = |other: &Header| (other.place, other.count) == (header.place, header.count);
        self.cells.iter().find(|(other, _)| other.as_ref().is_some_and(same)).map(|(_, cell)| cell)
    }

    /// The finished slices, damaged ones first: where a damaged header names the
    /// place of another slice, that one counts.
    fn in_order(&self) -> impl Iterator<Item = &Finished> {
        let done = || self.cells.iter().map(|(_, cell)| cell.wait(0));
        done().filter(|slice| !slice.is_good).chain(done().filter(|slice| slice.is_good))
    }
}

/// Decodes an FFV1 stream of versions 0, 1 and 3.
///
/// Slices whose checksum or data is wrong, or that are missing, keep what the
/// picture before had there, up to the next key picture. A packet whose
/// beginning can't be read is an error, and decoding can go on after it.
pub struct Frontend {
    size: (u32, u32),
    form: Form,
    rgb: YuvKind,
    /// From the setup record.
    record: Option<Arc<Config>>,
    last: Option<Slices>,
    workers: Workers,
    stash: Arc<Stash<Finished>>,
    /// The pictures that were begun and not returned, with their slices.
    running: VecDeque<(usize, Task<AnyPicture>)>,
}

impl Frontend {
    /// For pictures of this size, which only the container knows. `threads` is
    /// how many slices to decode at once, 0 for as many as keep all processors
    /// busy. With 1, each picture comes out of the call that it went into.
    pub fn new(size: (u32, u32), threads: usize) -> Result<Frontend, Error> {
        let samples = u64::from(size.0) * u64::from(size.1);
        if samples == 0 || samples > MOST_PIXELS {
            return Err(Error::Decode(format!("FFV1 pictures of {}x{} can't be decoded", size.0, size.1)));
        }
        Ok(Frontend {
            size,
            form: Form::default(),
            rgb: YuvKind::of_video(Default::default(), size.1),
            record: None,
            last: None,
            workers: Workers::new(crate::codec::frame_threads::thread_count(threads)),
            stash: Arc::default(),
            running: VecDeque::new(),
        })
    }

    /// The form of the pictures from now on, [`Form::Eight`] without this.
    /// `rgb` is what YUV to make of RGB.
    pub fn set_form(&mut self, form: Form, rgb: YuvKind) {
        (self.form, self.rgb) = (form, rgb);
    }

    /// Takes the setup record, which version 3 has next to the track.
    pub fn configure(&mut self, record: &[u8]) -> Result<(), Error> {
        self.record = Some(Arc::new(Config::from_record(record)?));
        self.last = None;
        Ok(())
    }

    /// Takes a packet and returns the pictures that are ready, in order.
    pub fn decode_any(&mut self, data: &Bytes, pts: Duration) -> Result<Vec<AnyPicture>, Error> {
        if let Err(error) = self.start(data, pts) {
            // The next picture can't go on with what this one has learned.
            if let Some(last) = &mut self.last {
                last.cells.iter_mut().for_each(|(header, _)| *header = None);
            }
            return Err(error);
        }
        let mut pictures = Vec::new();
        while self.is_full() || self.running.front_mut().is_some_and(|(_, task)| task.is_done()) {
            let Some((_, task)) = self.running.pop_front() else { break };
            pictures.push(task.wait()?);
        }
        Ok(pictures)
    }

    /// Whether enough pictures are begun to keep all threads busy.
    fn is_full(&self) -> bool {
        let slices: usize = self.running.iter().skip(1).map(|(slices, _)| slices).sum();
        self.workers.at_once() == 1 || slices >= self.workers.at_once()
    }

    /// The pictures that are left at the end.
    pub fn flush_any(&mut self) -> Result<Vec<AnyPicture>, Error> {
        self.last = None;
        std::mem::take(&mut self.running).into_iter().map(|(_, task)| task.wait()).collect()
    }

    fn start(&mut self, data: &Bytes, pts: Duration) -> Result<(), Error> {
        if data.is_empty() {
            return Err(Error::Decode("an FFV1 packet is empty".into()));
        }
        let mut coder = RangeDecoder::new(data);
        let is_key = coder.bit(&Default::default(), &mut 128);
        let config = match (&self.record, &self.last) {
            (Some(config), _) => Arc::clone(config),
            (None, _) if is_key => {
                let config = Config::read(&mut coder)?;
                if config.version >= 3 {
                    return Err(Error::Decode("the FFV1 track has no setup record".into()));
                }
                Arc::new(config)
            }
            (None, Some(last)) => Arc::clone(&last.config),
            (None, None) => return Err(Error::Decode("FFV1 begins without a key picture".into())),
        };
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);

        let mut cells: Vec<(Option<Header>, Cell)> = Vec::new();
        let last = self.last.take();
        let mut begin = |place: Place, spare: &Arc<Stash<Finished>>| {
            let (cell, writer) = Bands::new(1, Arc::clone(spare), |_| Finished::default());
            let before = match &place {
                Place::Coded(_, header, _) if !is_key => {
                    last.as_ref().and_then(|last| last.at(header)).cloned()
                }
                _ => None,
            };
            let header = match &place {
                Place::Coded(_, header, _) => Some(*header),
                Place::Missing(_) => None,
            };
            let job = SliceJob {
                config: Arc::clone(&config),
                data: data.clone(),
                place,
                is_key,
                before,
                last: last.clone(),
            };
            let task = self.workers.run(move |_| {
                job.run(writer);
                Ok(())
            });
            cells.push((header, cell));
            task
        };
        // Dropping a task would cancel it, so all are kept to the end.
        let mut tasks = Vec::new();
        let mut is_there = vec![false; (config.raster.0 * config.raster.1) as usize];
        if config.version < 3 {
            is_there[0] = true;
            let area = Area { x: 0, y: 0, width, height };
            tasks.push(begin(Place::Coded(0..data.len(), Header::WHOLE, area), &self.stash));
        } else {
            for span in spans(data, config.has_crc) {
                let mut coder = RangeDecoder::new(&data[span.clone()]);
                if span.start == 0 {
                    coder.bit(&Default::default(), &mut 128);
                }
                let Some(header) = Header::read(&mut coder, &config) else { continue };
                let area = Area::in_raster(header.place, header.count, config.raster, (width, height));
                for y in header.place[1]..header.place[1] + header.count[1] {
                    let start = (y * config.raster.0 + header.place[0]) as usize;
                    is_there[start..start + header.count[0] as usize].fill(true);
                }
                tasks.push(begin(Place::Coded(span, header, area), &self.stash));
                if tasks.len() > is_there.len() {
                    break;
                }
            }
        }
        for (i, _) in is_there.iter().enumerate().filter(|(_, is_there)| !**is_there) {
            let i = i as u32;
            let place = [i % config.raster.0, i / config.raster.0];
            let area = Area::in_raster(place, [1; 2], config.raster, (width, height));
            tasks.push(begin(Place::Missing(area), &self.stash));
        }

        let count = cells.len();
        let slices = Slices { config, cells };
        self.last = Some(slices.clone());
        let (size, form, rgb) = (self.size, self.form, self.rgb);
        let task = self.workers.run(move |_| {
            let _tasks = tasks;
            Ok(assemble(&slices, size, pts, form, rgb))
        });
        self.running.push_back((count, task));
        Ok(())
    }
}

/// Where the slices of a packet are, in order, each without what stands behind
/// it. Damaged sizes hide those before them.
fn spans(data: &Bytes, has_crc: bool) -> Vec<Range<usize>> {
    let footer = if has_crc { 8 } else { 3 };
    let mut spans = Vec::new();
    let mut end = data.len();
    while let Some(size_at) = end.checked_sub(footer).filter(|_| end > 0) {
        let size = &data[size_at..size_at + 3];
        let size = usize::from(size[0]) << 16 | usize::from(size[1]) << 8 | usize::from(size[2]);
        let Some(start) = size_at.checked_sub(size) else { break };
        spans.push(start..size_at);
        end = start;
    }
    spans.reverse();
    spans
}

enum Place {
    /// A slice of the packet, its header, and where its samples are.
    Coded(Range<usize>, Header, Area),
    /// Nothing in the packet is for this.
    Missing(Area),
}

struct SliceJob {
    config: Arc<Config>,
    data: Bytes,
    place: Place,
    is_key: bool,
    /// The same slice of the picture before, if this one goes on with it.
    before: Option<Cell>,
    /// The picture before, for what is damaged.
    last: Option<Slices>,
}

impl SliceJob {
    fn run(self, mut writer: BandWriter<Finished>) {
        let config = &*self.config;
        let layout = config.layout;
        let mut out = writer.spare().unwrap_or_default();
        let old = out.learned.get_mut().unwrap_or_else(PoisonError::into_inner).take();
        let area = match &self.place {
            Place::Coded(_, _, area) | Place::Missing(area) => *area,
        };
        out.samples.resize(layout, area);
        let learned = match &self.place {
            Place::Coded(span, header, _) => self.read(span.clone(), header, old, &mut out.samples),
            Place::Missing(_) => None,
        };
        out.is_good = learned.is_some();
        if !out.is_good {
            // What nothing is known of is grey.
            out.samples.planes.iter_mut().for_each(|plane| plane.fill(1 << (config.bits - 1)));
            if let Some(last) = self.last.as_ref().filter(|last| last.config.layout == layout) {
                last.in_order().for_each(|slice| out.samples.copy_from(layout, &slice.samples));
            }
        }
        out.learned = Mutex::new(learned);
        writer.publish(out);
    }

    /// Reads the samples and returns what was learned from them, if nothing is
    /// damaged.
    fn read(
        &self,
        span: Range<usize>,
        header: &Header,
        old: Option<Learned>,
        out: &mut Samples,
    ) -> Option<Learned> {
        let config = &*self.config;
        if config.has_crc && config.version >= 3 && crc(self.data.get(span.start..span.end + 8)?) != 0 {
            return None;
        }
        let mut learned = if self.is_key {
            Learned::new(config, header, old)
        } else {
            let before = self.before.as_ref()?.wait(0);
            let learned = before.learned.lock().unwrap_or_else(PoisonError::into_inner).take();
            learned?
        };
        let data = &self.data[span.clone()];
        let mut coder = RangeDecoder::new(data);
        if span.start == 0 {
            coder.bit(&Default::default(), &mut 128);
        }
        if config.version >= 3 {
            Header::read(&mut coder, config)?;
        } else if self.is_key {
            Config::read(&mut coder).ok()?;
        }
        read_samples(config, header, coder, data, &mut learned, out)?;
        Some(learned)
    }
}

/// Puts the slices together.
fn assemble(slices: &Slices, size: (u32, u32), pts: Duration, form: Form, rgb: YuvKind) -> AnyPicture {
    let layout = slices.config.layout;
    let whole = Area { x: 0, y: 0, width: size.0 as usize, height: size.1 as usize };
    let mut picture = Samples::default();
    picture.resize(layout, whole);
    let mut lost = 0;
    for slice in slices.in_order() {
        for (i, (plane, theirs)) in picture.planes.iter_mut().zip(&slice.samples.planes).enumerate() {
            let area = slice.samples.area.in_plane(layout, i);
            copy_area(plane, whole.in_plane(layout, i), theirs, area);
        }
        if !slice.is_good {
            let Area { width, height, .. } = slice.samples.area;
            lost += (width.div_ceil(16) * height.div_ceil(16)) as u32;
        }
    }
    let planar = Planar {
        pts,
        width: size.0,
        height: size.1,
        layout,
        bits: slices.config.bits,
        planes: picture.planes,
        concealed_macroblocks: lost,
    };
    planar.into_form(form, rgb)
}

/// The frames among these pictures. Only for [`Form::Eight`], which gives no
/// others.
fn frames(pictures: Vec<AnyPicture>) -> Vec<Frame> {
    let frame = |picture| match picture {
        AnyPicture::Eight(frame) => Some(frame),
        _ => None,
    };
    pictures.into_iter().filter_map(frame).collect()
}

impl Decoder for Frontend {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>, Error> {
        self.form = Form::Eight;
        Ok(frames(self.decode_any(&packet.data, packet.pts)?))
    }

    fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        Ok(frames(self.flush_any()?))
    }
}
