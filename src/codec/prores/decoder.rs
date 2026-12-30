//! Packets in, pictures out.
//!
//! Every picture stands for itself, so several are decoded at once, and each in
//! bands ([`picture`](super::picture)) side by side. Only a damaged slice looks
//! at the picture before; the jobs start in order, and none waits for one that
//! comes later ([`frame_threads`](crate::codec::frame_threads)).

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use super::picture::{Band, BandJob, Before, Coded, Kind, Shape};
use crate::codec::ffv1::{AnyPicture, Colours, Form, Layout, Planar};
use crate::codec::frame_threads::{thread_count, Bands, Stash, Task, Workers};
use crate::media::{Decoder, DeepFrame, Frame, Packet};
use crate::Error;

/// Larger pictures are taken as damage. This is 16384 by 16384.
const MOST_PIXELS: u64 = 1 << 28;

/// Decodes ProRes of all six kinds, progressive and interlaced. Alpha is passed
/// over.
///
/// Slices that are damaged keep what the picture before had there. A packet
/// whose headers are damaged is an error, and decoding can go on after it.
pub struct Frontend {
    form: Form,
    before: Before,
    workers: Workers,
    stash: Arc<Stash<Band>>,
    running: VecDeque<Task<AnyPicture>>,
}

impl Frontend {
    /// `threads` is how many bands to decode at once, 0 for as many as keep all
    /// processors busy. With 1, each picture comes out of the call that it went
    /// into.
    pub fn new(threads: usize) -> Frontend {
        Frontend {
            form: Form::default(),
            before: None,
            workers: Workers::new(thread_count(threads)),
            stash: Arc::default(),
            running: VecDeque::new(),
        }
    }

    /// The form of the pictures from now on, [`Form::Eight`] without this. The
    /// samples of 4:2:2 have 10 bits, those of 4:4:4 have 12.
    pub fn set_form(&mut self, form: Form) {
        self.form = form;
    }

    /// Takes a packet and returns the pictures that are ready, in order.
    pub fn decode_any(&mut self, data: &Bytes, pts: Duration) -> Result<Vec<AnyPicture>, Error> {
        self.start(data, pts)?;
        let mut pictures = Vec::new();
        while self.is_full() || self.running.front_mut().is_some_and(|task| task.is_done()) {
            let Some(task) = self.running.pop_front() else { break };
            pictures.push(task.wait()?);
        }
        Ok(pictures)
    }

    /// Whether enough pictures are begun to keep all threads busy.
    fn is_full(&self) -> bool {
        let bands = self.before.as_ref().map_or(1, |(_, bands)| bands.len());
        let at_once = self.workers.at_once();
        at_once == 1 || self.running.len().saturating_sub(1) * bands >= at_once
    }

    /// The pictures that are left at the end.
    pub fn flush_any(&mut self) -> Result<Vec<AnyPicture>, Error> {
        self.before = None;
        std::mem::take(&mut self.running).into_iter().map(|task| task.wait()).collect()
    }

    fn start(&mut self, data: &Bytes, pts: Duration) -> Result<(), Error> {
        let coded = Arc::new(Coded::read(data, self.form)?);
        let shape = coded.shape;
        if shape.width as u64 * shape.height as u64 > MOST_PIXELS {
            return Err(Error::Decode(format!("ProRes pictures of {}x{} can't be decoded", shape.width, shape.height)));
        }
        let rows = shape.rows();
        // Twice as many bands as threads, so that a slow one holds nobody up.
        let wanted = match self.workers.at_once() {
            1 => 1,
            threads => 2 * threads,
        };
        let rows_each = rows.div_ceil(wanted);
        let before = self.before.take();
        let mut tasks = Vec::new();
        let bands = (0..rows.div_ceil(rows_each)).map(|index| {
            let (cell, writer) = Bands::new(1, Arc::clone(&self.stash), |_| Band::default());
            let first = index * rows_each;
            let job = BandJob {
                coded: Arc::clone(&coded),
                first,
                count: rows_each.min(rows - first),
                index,
                before: before.clone(),
            };
            tasks.push(self.workers.run(move |_| {
                job.run(writer);
                Ok(())
            }));
            cell
        });
        let bands = Arc::new(bands.collect::<Vec<_>>());
        self.before = Some((shape, Arc::clone(&bands)));
        self.running.push_back(self.workers.run(move |_| {
            // Dropping a task would cancel it.
            let _tasks = tasks;
            Ok(assembled(&shape, &bands, pts))
        }));
        Ok(())
    }
}

/// The picture out of its bands.
fn assembled(shape: &Shape, bands: &[Arc<Bands<Band>>], pts: Duration) -> AnyPicture {
    fn joined<S: Kind>(shape: &Shape, bands: &[Arc<Bands<Band>>]) -> [Vec<S>; 3] {
        std::array::from_fn(|plane| {
            let (width, height) = shape.plane_size(plane, shape.height);
            let mut out = Vec::with_capacity(width * height);
            bands.iter().for_each(|band| out.extend_from_slice(&S::planes(band.wait(0))[plane]));
            out
        })
    }
    let (width, height) = (shape.width as u32, shape.height as u32);
    let strides = [0, 1, 2].map(|plane| shape.plane_size(plane, 0).0);
    let concealed_macroblocks = bands.iter().map(|band| band.wait(0).concealed).sum();
    match shape.form {
        Form::Eight => {
            let planes = joined(shape, bands);
            AnyPicture::Eight(Frame { pts, width, height, planes, strides, concealed_macroblocks })
        }
        Form::Deep => {
            let bit_depths = [shape.bits() as u8; 2];
            AnyPicture::Deep(DeepFrame { pts, width, height, bit_depths, planes: joined(shape, bands), strides })
        }
        Form::Whole => {
            let across = u32::from(!shape.is_444);
            AnyPicture::Whole(Planar {
                pts,
                width,
                height,
                layout: Layout { colours: Colours::Yuv { across, down: 0 }, alpha: false },
                bits: shape.bits(),
                planes: joined(shape, bands).into(),
                concealed_macroblocks,
            })
        }
    }
}

impl std::fmt::Debug for Frontend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frontend").field("form", &self.form).field("running", &self.running.len()).finish()
    }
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

fn frames(pictures: Vec<AnyPicture>) -> Vec<Frame> {
    let frame = |picture| match picture {
        AnyPicture::Eight(frame) => Some(frame),
        _ => None,
    };
    pictures.into_iter().filter_map(frame).collect()
}
