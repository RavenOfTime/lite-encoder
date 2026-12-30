//! Pictures in, packets out: version 3 with the range coder.
//!
//! A picture is cut into slices that are coded side by side. Between key
//! pictures a slice goes on with what the same slice of the picture before
//! learned, so it waits for that one, as in [`decoder`](super::decoder).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use super::config::{Coder, Config, QuantSet};
use super::crc::crc;
use super::planar::Layout;
use super::range::{Moves, RangeEncoder};
use super::slice::{write_samples, Area, Header, Learned};
use crate::codec::frame_threads::{BandWriter, Bands, Stash, Task, Workers};
use crate::media::{Codec, Encoder, Frame, Packet, PixelAspect, TrackId};
use crate::Error;

/// What is up to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Whether samples two places away have a part in the context. Files get
    /// 1 to 3 % smaller, and take longer.
    pub wide_context: bool,
    /// Pictures from one key picture to the next. Archives often want 1, so that
    /// damage stays in one picture.
    pub keyframe_interval: u32,
    /// About how many slices, or `None` for what suits the size.
    pub slices: Option<u32>,
    /// Whether slices have a checksum.
    pub has_crc: bool,
    pub pixel_aspect: PixelAspect,
    /// How many slices to code at once, 0 for as many as keep all processors
    /// busy. The files do not depend on it.
    pub threads: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            wide_context: false,
            keyframe_interval: 12,
            slices: None,
            has_crc: true,
            pixel_aspect: PixelAspect::SQUARE,
            threads: 0,
        }
    }
}

/// How many differences there are of each level, from 0 on, for the five that make
/// a context: between the neighbours to the left, above and to the right, and
/// with a wide context those two places away. Found by trying what makes real
/// pictures small.
const NEAR: [&[u32]; 5] =
    [&[1, 1, 2, 7, 18, 99], &[1, 1, 3, 11, 28, 84], &[1, 2, 5, 9, 29, 82], &[128], &[128]];
const WIDE: [&[u32]; 5] =
    [&[1, 1, 2, 4, 10, 110], &[1, 1, 2, 4, 16, 104], &[1, 4, 123], &[2, 4, 122], &[1, 4, 123]];

/// The largest slice, in samples of luma: its size has to fit into 24 bits.
const MOST_IN_SLICE: u64 = 1 << 22;

/// Coded slice, and what the next picture goes on with.
#[derive(Debug, Default)]
struct Coded {
    data: Vec<u8>,
    learned: Mutex<Option<Learned>>,
}

type Cell = Arc<Bands<Coded>>;

/// Encodes 8-bit 4:2:0 pictures without any loss.
pub struct Ffv1Encoder {
    track: TrackId,
    size: (u32, u32),
    config: Arc<Config>,
    record: Vec<u8>,
    interval: u32,
    /// The shape of a pixel.
    shape: [u32; 2],
    /// Pictures since the last key picture, that one included.
    since_key: u32,
    last: Vec<Cell>,
    workers: Workers,
    stash: Arc<Stash<Coded>>,
    running: VecDeque<Running>,
}

struct Running {
    pts: Duration,
    is_key: bool,
    slices: Vec<(Cell, Task<()>)>,
}

/// A raster of about `count` places for a picture of this size.
fn raster(count: Option<u32>, (width, height): (u32, u32)) -> (u32, u32) {
    let pixels = u64::from(width) * u64::from(height);
    // Of 1080 lines each has 480x270 pixels.
    let suited = (pixels / 129_600) as u32;
    // Larger pictures than CIF have to have 4, so that they can be decoded fast.
    let least = pixels.div_ceil(MOST_IN_SLICE).max(if pixels > 101_376 { 4 } else { 1 }) as u32;
    let count = count.unwrap_or(suited).clamp(least, 1024.max(least));
    // A slice has half as many samples of chroma as of luma, rounded up, and they
    // begin at half its place, rounded down. So where an odd width ends, a slice
    // that begins at an odd place would leave out the last column.
    let fits = |count: u32, size: u32| {
        let last = (u64::from(count - 1) * u64::from(size) / u64::from(count)) as u32;
        count <= size.div_ceil(2) && (size.is_multiple_of(2) || last.is_multiple_of(2))
    };
    // The nearest number that can be had in a way that is not very uneven.
    let ways = (least..=2 * count + 4).flat_map(|count| {
        let ways = (1..=count).filter(move |across| count % across == 0);
        ways.map(move |across| (across, count / across))
    });
    let badness = |&(across, down): &(u32, u32)| {
        let ratio = 100 * across.max(down) / across.min(down);
        ((across * down).abs_diff(count) + ratio.saturating_sub(200) / 50, ratio, down)
    };
    ways.filter(|way| fits(way.0, width) && fits(way.1, height)).min_by_key(badness).unwrap_or((1, 1))
}

impl Ffv1Encoder {
    pub fn new(width: u32, height: u32, settings: Settings) -> Result<Self, Error> {
        if width == 0 || height == 0 || u64::from(width) * u64::from(height) > 1 << 28 {
            return Err(Error::Encode(format!("FFV1 pictures can't be {width}x{height}")));
        }
        let steps = if settings.wide_context { WIDE } else { NEAR }.map(<[u32]>::to_vec);
        let delta = Moves::better_delta();
        let config = Config {
            version: 3,
            coder: Coder::Range,
            moves: Moves::new(&delta),
            layout: Layout::YUV420,
            bits: 8,
            raster: raster(settings.slices, (width, height)),
            sets: vec![QuantSet::new(&steps).expect("levels that fill the tables")],
            initial: vec![None],
            has_crc: settings.has_crc,
            intra: settings.keyframe_interval <= 1,
        };
        Ok(Ffv1Encoder {
            track: TrackId(0),
            size: (width, height),
            record: config.to_record(&delta),
            config: Arc::new(config),
            interval: settings.keyframe_interval.max(1),
            shape: [settings.pixel_aspect.width(), settings.pixel_aspect.height()],
            since_key: 0,
            last: Vec::new(),
            workers: Workers::new(crate::codec::frame_threads::thread_count(settings.threads)),
            stash: Arc::default(),
            running: VecDeque::new(),
        })
    }

    /// The track that the packets are for.
    pub fn set_track(&mut self, track: TrackId) {
        self.track = track;
    }

    fn start(&mut self, frame: &Frame, is_key: bool) -> Result<(), Error> {
        if (frame.width, frame.height) != self.size {
            return Err(Error::Encode(format!(
                "a picture of {}x{} in a track of {}x{}",
                frame.width, frame.height, self.size.0, self.size.1
            )));
        }
        let is_key = is_key || self.last.is_empty() || self.since_key >= self.interval;
        self.since_key = if is_key { 1 } else { self.since_key + 1 };
        let frame = Arc::new(frame.clone());
        let raster = self.config.raster;
        let size = (self.size.0 as usize, self.size.1 as usize);
        let mut slices = Vec::new();
        for i in 0..raster.0 * raster.1 {
            let place = [i % raster.0, i / raster.0];
            let area = Area::in_raster(place, [1; 2], raster, size);
            let header = Header { place, count: [1; 2], sets: [0; 3] };
            let (cell, writer) = Bands::new(1, Arc::clone(&self.stash), |_| Coded::default());
            let before = (!is_key).then(|| Arc::clone(&self.last[i as usize]));
            let job = SliceJob {
                config: Arc::clone(&self.config),
                frame: Arc::clone(&frame),
                header,
                area,
                shape: self.shape,
                is_first: i == 0,
                before,
            };
            slices.push((cell, self.workers.run(move |_| job.run(writer))));
        }
        self.last = slices.iter().map(|(cell, _)| Arc::clone(cell)).collect();
        self.running.push_back(Running { pts: frame.pts, is_key, slices });
        Ok(())
    }

    fn take(&mut self, mut running: Running) -> Result<Packet, Error> {
        let mut data = Vec::new();
        for (cell, task) in running.slices.drain(..) {
            task.wait()?;
            data.extend_from_slice(&cell.wait(0).data);
        }
        Ok(Packet { track: self.track, pts: running.pts, keyframe: running.is_key, data: data.into() })
    }

    fn push(&mut self, frame: &Frame, is_key: bool) -> Result<Vec<Packet>, Error> {
        self.start(frame, is_key)?;
        let mut packets = Vec::new();
        while let Some(first) = self.running.front_mut() {
            let is_done = first.slices.iter_mut().all(|(_, task)| task.is_done());
            let behind = (self.running.len() - 1) * self.last.len();
            if !is_done && behind < self.workers.at_once() {
                break;
            }
            let Some(first) = self.running.pop_front() else { break };
            packets.push(self.take(first)?);
        }
        Ok(packets)
    }
}

struct SliceJob {
    config: Arc<Config>,
    frame: Arc<Frame>,
    header: Header,
    area: Area,
    shape: [u32; 2],
    is_first: bool,
    /// The same slice of the picture before, if this one goes on with it.
    before: Option<Cell>,
}

impl SliceJob {
    fn run(self, mut writer: BandWriter<Coded>) -> Result<(), Error> {
        let config = &*self.config;
        let mut out = writer.spare().unwrap_or_default();
        let old = out.learned.get_mut().unwrap_or_else(PoisonError::into_inner).take();
        let mut learned = match &self.before {
            None => Learned::new(config, &self.header, old),
            Some(before) => {
                let before = before.wait(0);
                let learned = before.learned.lock().unwrap_or_else(PoisonError::into_inner).take();
                learned.ok_or_else(|| Error::Encode("the picture before could not be coded".into()))?
            }
        };
        out.data.clear();
        let mut coder = RangeEncoder::new(std::mem::take(&mut out.data));
        if self.is_first {
            coder.bit(&Moves::default(), &mut 128, self.before.is_none());
        }
        self.header.write(&mut coder, config, self.shape);
        let Frame { planes, strides, .. } = &*self.frame;
        let planes = [0, 1, 2].map(|i| (&planes[i][..], strides[i]));
        write_samples(config, &self.header, self.area, planes, &mut learned, &mut coder);

        let mut data = coder.finish_slice(&config.moves);
        let size = u32::try_from(data.len()).ok().filter(|size| size >> 24 == 0);
        let size = size.ok_or_else(|| Error::Encode("an FFV1 slice is too large; use more slices".into()))?;
        data.extend(&size.to_be_bytes()[1..]);
        if config.has_crc {
            // No error is known of.
            data.push(0);
            data.extend(crc(&data).to_be_bytes());
        }
        out.data = data;
        out.learned = Mutex::new(Some(learned));
        writer.publish(out);
        Ok(())
    }
}

impl Encoder for Ffv1Encoder {
    fn codec(&self) -> Codec {
        Codec::FFV1
    }

    fn extra_data(&self) -> Vec<u8> {
        self.record.clone()
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.push(frame, false)
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.push(frame, true)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        std::mem::take(&mut self.running).into_iter().map(|running| self.take(running)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_suit_the_size_of_the_picture() {
        assert_eq!(raster(None, (1, 1)), (1, 1));
        assert_eq!(raster(None, (352, 288)), (1, 1));
        assert_eq!(raster(None, (640, 480)), (2, 2));
        assert_eq!(raster(None, (1920, 1080)), (4, 4));
        assert_eq!(raster(None, (3840, 2160)), (8, 8));
        assert_eq!(raster(Some(24), (1920, 1080)), (6, 4));
        assert_eq!(raster(Some(7), (1280, 720)), (3, 2));
        // At least 4 for more than CIF, and no more than there are samples.
        assert_eq!(raster(Some(1), (1920, 1080)), (2, 2));
        assert_eq!(raster(Some(16), (4, 4)), (2, 2));
        // The last slice would begin at 235 of 353 columns.
        assert_eq!(raster(Some(6), (353, 288)), (2, 3));
        // Some odd sizes leave little choice: 1367x767 has none between 11x1 and 8x10.
        for size in [(353, 289), (645, 363), (1367, 767), (1919, 1079), (999, 1001)] {
            for count in 1..70 {
                let (across, down) = raster(Some(count), size);
                let (got, wanted) = (across * down, count.max(4));
                assert!(got >= 4 && 5 * got >= wanted && got <= 2 * wanted + 4, "{got} for {count} of {size:?}");
                let whole = (size.0 as usize, size.1 as usize);
                let area = Area::in_raster([across - 1, down - 1], [1; 2], (across, down), whole);
                assert_eq!((area.x % 2, area.y % 2), (0, 0), "{count} slices");
            }
        }
    }
}
