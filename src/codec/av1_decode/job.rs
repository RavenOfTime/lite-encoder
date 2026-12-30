//! Decoding one picture from start to end.
//!
//! First its symbols are parsed, all of them, so that the next picture can
//! start. Then its rows of superblocks are reconstructed one after the other.
//! The filters follow them, on a thread of their own if there is one, and
//! publish the rows.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

use super::cdf::Cdfs;
use super::finish::{self, Finisher};
use super::frame::Frame;
use super::header::FrameHeader;
use super::inter::References;
use super::motion_field;
use super::picture::{Band, Layout, Parsed, Picture, SampleWriter, Samples, Stored};
use super::reconstruct::{Buffers, Reconstructor, Window};
use super::records::Records;
use super::sequence::SequenceHeader;
use super::tile::{err, TileDecoder, Work};
use super::turns::Turns;
use super::Av1Frame;
use crate::codec::frame_threads::{BandWriter, Bands, Stash, Stop, Task, Workers};
use crate::Error;

/// A picture to be decoded.
pub struct Job {
    pub coded: Coded,
    pub writers: Writers,
    /// Whether the picture is to be output, and whether with film grain.
    pub output: Option<bool>,
}

/// What a picture is decoded from.
pub struct Coded {
    /// Its headers. The samples are what the job publishes.
    pub picture: Arc<Picture>,
    /// The picture that the CDFs and the segment ids come from.
    pub primary: Option<Arc<Picture>>,
    /// The references from `LAST_FRAME` on. None in an intra frame.
    pub references: Vec<Arc<Picture>>,
    /// The data of each tile.
    pub tiles: Vec<Vec<u8>>,
}

/// The right to publish a picture. Dropping it publishes blank rows.
pub struct Writers {
    parsed: BandWriter<Parsed>,
    samples: SampleWriter,
}

#[cfg(test)]
impl Writers {
    /// Publishes everything at once.
    pub fn publish(
        mut self,
        parsed: Parsed,
        bands: usize,
        sample: impl Fn(usize) -> (Band<u8>, Band<u16>),
    ) {
        self.parsed.publish(parsed);
        for band in (0..bands).map(sample) {
            match &mut self.samples {
                SampleWriter::Small(bands) => bands.publish(band.0),
                SampleWriter::Deep(bands) => bands.publish(band.1),
            }
        }
    }
}

/// A row of superblocks before the filters, and what they know of its blocks.
type Row<S> = (Arc<Frame>, Band<S>);

/// Where rows go once they are reconstructed.
enum Next<'a, S> {
    Here(Box<Finisher<'a, S>>),
    /// To the job that finishes them.
    There(mpsc::Sender<Row<S>>),
}

/// The jobs that decode one picture. Dropping it cancels them.
pub struct Running {
    /// The last one gives the picture.
    tasks: Vec<Task<Option<Av1Frame>>>,
    is_sound: Arc<AtomicBool>,
}

impl Running {
    /// Whether [`Self::wait`] will not wait.
    pub fn is_done(&mut self) -> bool {
        self.tasks.iter_mut().all(Task::is_done)
    }

    /// Whether it is known that there is no error in the picture.
    pub fn is_sound(&self) -> bool {
        self.is_sound.load(Ordering::Relaxed)
    }

    /// The picture, if it is to be output.
    pub fn wait(self) -> Result<Option<Av1Frame>, Error> {
        let mut frame = None;
        // If one fails, those after it only say that something is missing.
        for task in self.tasks {
            frame = task.wait()?;
        }
        Ok(frame)
    }
}

/// The threads, and the buffers of pictures that nothing refers to any more.
pub struct Factory {
    workers: Workers,
    turns: Arc<Turns>,
    stashes: Arc<Stashes>,
}

#[derive(Default)]
struct Stashes {
    parsed: Arc<Stash<Parsed>>,
    frames: Stash<Frame>,
    small: SampleStashes<u8>,
    deep: SampleStashes<u16>,
}

/// The buffers for one type of samples. A stream has no use for the other.
struct SampleStashes<S> {
    bands: Arc<Stash<Band<S>>>,
    workspaces: Stash<Box<Workspace<S>>>,
    finishing: Stash<Box<finish::Buffers<S>>>,
}

impl<S> Default for SampleStashes<S> {
    fn default() -> Self {
        SampleStashes {
            bands: Arc::default(),
            workspaces: Stash::default(),
            finishing: Stash::default(),
        }
    }
}

/// A type of samples that there are stashes for.
trait Stashed: Stored {
    fn of(stashes: &Stashes) -> &SampleStashes<Self>;
}

impl Stashed for u8 {
    fn of(stashes: &Stashes) -> &SampleStashes<u8> {
        &stashes.small
    }
}

impl Stashed for u16 {
    fn of(stashes: &Stashes) -> &SampleStashes<u16> {
        &stashes.deep
    }
}

impl Factory {
    /// `threads` of them work at the same time, 0 standing for one on each
    /// processor. If that is one, it is the caller's.
    pub fn new(threads: usize) -> Factory {
        let threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, usize::from),
            threads => threads,
        };
        // Two for each picture. With two more pictures than turns there is
        // mostly one that need not wait; each takes 15 MB or so at 1080p.
        let count = if threads == 1 { 1 } else { 2 * (threads + 2) };
        Factory {
            workers: Workers::new(count),
            turns: Arc::new(Turns::new(threads)),
            stashes: Arc::default(),
        }
    }

    /// How many pictures are worth working on at a time, or none if each is
    /// done as soon as it is started.
    pub fn at_once(&self) -> usize {
        self.workers.at_once() / 2
    }

    /// A picture that nothing is known of but its headers, and the right to
    /// publish the rest.
    pub fn picture(
        &self,
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
    ) -> (Picture, Writers) {
        let layout = Layout::new(seq, header, true);
        let (samples, sample_writer) = if seq.bit_depth == 8 {
            let stash = self.stashes.small.bands.clone();
            let (bands, writer) = Bands::new(layout.count, stash, move |band| layout.blank(band));
            (Samples::Small(bands), SampleWriter::Small(writer))
        } else {
            let stash = self.stashes.deep.bands.clone();
            let (bands, writer) = Bands::new(layout.count, stash, move |band| layout.blank(band));
            (Samples::Deep(bands), SampleWriter::Deep(writer))
        };
        // Whoever reads this finds a picture without vectors and segments.
        let blank = |_| Parsed::default();
        let (parsed, parsed_writer) = Bands::new(1, self.stashes.parsed.clone(), blank);
        let (seq, header, turns) = (seq.clone(), header.clone(), self.turns.clone());
        let picture = Picture { seq, header, layout, samples, parsed, turns };
        (picture, Writers { parsed: parsed_writer, samples: sample_writer })
    }

    /// Starts to decode a picture.
    ///
    /// Jobs start in the order of these calls, and each waits only for jobs
    /// before it: for those of earlier pictures, and the filters for the
    /// reconstruction. [`crate::codec::frame_threads`] says why that is
    /// enough.
    pub fn decode(&self, job: Job) -> Running {
        let Job { coded, writers: Writers { parsed, samples }, output } = job;
        match samples {
            SampleWriter::Small(bands) => self.decode_as(coded, parsed, bands, output),
            SampleWriter::Deep(bands) => self.decode_as(coded, parsed, bands, output),
        }
    }

    /// The same with the type of the samples known, which goes for everything
    /// behind this.
    fn decode_as<S: Stashed>(
        &self,
        coded: Coded,
        parsed: BandWriter<Parsed>,
        bands: BandWriter<Band<S>>,
        output: Option<bool>,
    ) -> Running {
        let (picture, stashes) = (coded.picture.clone(), self.stashes.clone());
        let is_sound = Arc::new(AtomicBool::new(false));
        let sound = is_sound.clone();
        // Intra block copy reads finished rows of the picture itself. There
        // are no filters then.
        if self.at_once() == 0 || picture.header.allow_intrabc {
            let task = self.run(move |stop| {
                let own = S::of(&stashes);
                let mut buffers = own.finishing.take().unwrap_or_default();
                let finisher = Finisher::new(&picture, output, bands, &own.bands, &mut buffers);
                let next = Next::Here(Box::new(finisher));
                let result = stashes.reconstruct(coded, parsed, &sound, next, stop);
                own.finishing.put(buffers);
                result
            });
            return Running { tasks: vec![task], is_sound };
        }
        let (sender, rows) = mpsc::channel();
        let first = self.run({
            let stashes = stashes.clone();
            move |stop| stashes.reconstruct(coded, parsed, &sound, Next::There(sender), stop)
        });
        let second = self.run(move |stop| {
            let own = S::of(&stashes);
            let mut buffers = own.finishing.take().unwrap_or_default();
            let mut finisher =
                Finisher::new(&picture, output, bands, &own.bands, &mut buffers);
            for _ in 0..picture.layout.count {
                stop.check()?;
                let row = rows.try_recv().or_else(|_| picture.turns.pause(|| rows.recv()));
                let Ok((frame, planes)) = row else {
                    return err("AV1 picture is not reconstructed to its end");
                };
                finisher.superblock_row(&frame, planes);
                stashes.keep(frame);
            }
            let frame = finisher.finish();
            own.finishing.put(buffers);
            Ok(frame)
        });
        Running { tasks: vec![first, second], is_sound }
    }

    /// Starts to output a picture that is there already.
    pub fn show(&self, picture: Arc<Picture>, output: Option<bool>) -> Running {
        let show = move |_: &Stop| Ok(output.map(|film_grain| picture.output(film_grain)));
        Running { tasks: vec![self.run(show)], is_sound: Arc::new(AtomicBool::new(true)) }
    }

    fn run(
        &self,
        job: impl FnOnce(&Stop) -> Result<Option<Av1Frame>, Error> + Send + 'static,
    ) -> Task<Option<Av1Frame>> {
        let turns = self.turns.clone();
        self.workers.run(move |stop| turns.work(|| job(stop)))
    }
}

impl Stashes {
    /// Reconstructs a picture. Gives it if the rows are finished here and it
    /// is to be output.
    fn reconstruct<S: Stashed>(
        &self,
        coded: Coded,
        parsed: BandWriter<Parsed>,
        is_sound: &AtomicBool,
        next: Next<S>,
        stop: &Stop,
    ) -> Result<Option<Av1Frame>, Error> {
        let mut workspace = S::of(self).workspaces.take().unwrap_or_default();
        let result = workspace.parse(coded, parsed, self, stop).and_then(|picture| {
            is_sound.store(true, Ordering::Relaxed);
            workspace.reconstruct(&picture, next, self, stop)
        });
        // Lets go of the pictures, so that their buffers can be used again.
        workspace.refs.release();
        S::of(self).workspaces.put(workspace);
        result
    }

    /// Keeps the buffers of a frame for another one if nobody else needs them
    /// any more.
    fn keep(&self, frame: Arc<Frame>) {
        if let Some(frame) = Arc::into_inner(frame) {
            self.frames.put(frame);
        }
    }
}

/// What reconstructing a picture works with. It lives on from picture to
/// picture, so that none has to allocate anything once there were a few of its
/// size.
struct Workspace<S> {
    frame: Frame,
    refs: References,
    work: Work,
    /// Of each tile.
    records: Vec<Records>,
    /// The CDFs every tile starts with, and those of the current tile.
    cdfs: Box<Cdfs>,
    tile_cdfs: Box<Cdfs>,
    window: Window<S>,
    buffers: Buffers<S>,
}

impl<S: Stored> Default for Workspace<S> {
    fn default() -> Self {
        Workspace {
            frame: Frame::default(),
            refs: References::default(),
            work: Work::default(),
            records: Vec::new(),
            cdfs: Box::default(),
            tile_cdfs: Box::default(),
            window: Window::default(),
            buffers: Buffers::default(),
        }
    }
}

impl<S: Stashed> Workspace<S> {
    /// Parses all tiles and publishes what later pictures use of that. Gives
    /// the picture, in which nothing can be wrong after this.
    fn parse(
        &mut self,
        coded: Coded,
        mut writer: BandWriter<Parsed>,
        stashes: &Stashes,
        stop: &Stop,
    ) -> Result<Arc<Picture>, Error> {
        let Coded { picture, primary, references, tiles } = coded;
        let mut parsed = writer.spare().unwrap_or_default();
        self.frame = stashes.frames.take().unwrap_or_default();
        let (seq, header) = (&*picture.seq, &*picture.header);
        match &primary {
            Some(primary) => self.cdfs.clone_from(&primary.parsed().cdfs),
            None => self.cdfs = Cdfs::new(header.quant.base_q_idx),
        }
        self.cdfs.clear_counters();
        // load_previous_segment_ids() (7.20).
        self.refs.segment_ids.clear();
        if let Some(primary) = primary.filter(|p| p.has_size_of(header)) {
            if header.segmentation.enabled {
                self.refs.segment_ids.extend_from_slice(&primary.parsed().segment_ids);
            }
        }
        if !header.frame_type.is_intra() {
            self.refs.set_up(seq, header, references);
        }
        self.frame.start(seq, header);
        self.work.start(header, seq.planes());
        self.records.resize_with(tiles.len().max(self.records.len()), Records::default);
        for (number, (data, records)) in tiles.iter().zip(&mut self.records).enumerate() {
            self.tile_cdfs.clone_from(&self.cdfs);
            let Workspace { frame, work, tile_cdfs, refs, .. } = self;
            TileDecoder::new(seq, header, frame, records, work, tile_cdfs, refs, number, data)
                .decode(stop)?;
            if number == header.tiles.context_update_tile_id
                && !header.disable_frame_end_update_cdf
            {
                parsed.cdfs.clone_from(tile_cdfs);
            }
        }
        if header.disable_frame_end_update_cdf {
            parsed.cdfs.clone_from(&self.cdfs);
        }
        motion_field::save(&self.frame, header, seq.order_hint_bits, &mut parsed.saved_mvs);
        let segmentation = &header.segmentation;
        let segment_ids = if segmentation.enabled && !segmentation.update_map {
            &self.refs.segment_ids
        } else {
            &self.frame.segment_ids
        };
        parsed.segment_ids.clone_from(segment_ids);
        writer.publish(parsed);
        Ok(picture)
    }

    /// Reconstructs all rows.
    fn reconstruct(
        &mut self,
        picture: &Picture,
        mut next: Next<S>,
        stashes: &Stashes,
        stop: &Stop,
    ) -> Result<Option<Av1Frame>, Error> {
        let (seq, header) = (&*picture.seq, &*picture.header);
        let coded = Layout::new(seq, header, false);
        let sb_size4 = coded.sb_size() / 4;
        let tiles = &header.tiles;
        let frame = Arc::new(std::mem::take(&mut self.frame));
        let mut tile_row = 0;
        for row in 0..coded.count {
            stop.check()?;
            if tiles.row_starts[tile_row + 1] as usize <= row * sb_size4 {
                tile_row += 1;
            }
            let first_row = tiles.row_starts[tile_row] as usize / sb_size4;
            self.window.start(&coded, row, S::of(stashes).bands.take().unwrap_or_default());
            if let Next::Here(finisher) = &next {
                finisher.add_unfinished(&mut self.window.planes);
            }
            for records in &self.records[tile_row * tiles.cols()..][..tiles.cols()] {
                let mut reconstructor = Reconstructor {
                    seq,
                    frame: &frame,
                    records,
                    refs: &self.refs,
                    picture,
                    window: &mut self.window,
                    work: &mut self.buffers,
                };
                reconstructor.superblock_row(row - first_row);
            }
            self.window.keep_last_row(&coded);
            let planes = std::mem::take(&mut self.window.planes);
            match &mut next {
                Next::Here(finisher) => finisher.superblock_row(&frame, planes),
                // The other job has failed if this does, and says why.
                Next::There(rows) => {
                    if rows.send((frame.clone(), planes)).is_err() {
                        // The other job has failed, and says why.
                        break;
                    }
                }
            }
        }
        stashes.keep(frame);
        Ok(match next {
            Next::Here(finisher) => finisher.finish(),
            Next::There(_) => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    #[test]
    fn later_frames_start_from_the_cdfs_of_the_tile_the_header_names() {
        let parts = testing::first_frame(testing::GRAIN);
        assert_eq!(parts.tiles.len(), 2);
        let decode = |change: &dyn Fn(&mut FrameHeader)| {
            let mut header = (*parts.header).clone();
            change(&mut header);
            let factory = Factory::new(1);
            let (picture, writers) = factory.picture(&parts.seq, &Arc::new(header));
            let picture = Arc::new(picture);
            let coded = Coded {
                picture: picture.clone(),
                primary: None,
                references: Vec::new(),
                tiles: parts.tiles.clone(),
            };
            let running = factory.decode(Job { coded, writers, output: None });
            assert_eq!(running.wait().unwrap(), None);
            let workspace = factory.stashes.small.workspaces.take().unwrap();
            (picture.parsed().cdfs.clone(), workspace.tile_cdfs)
        };
        // The CDFs after the last tile are those of tile 1.
        let (saved, last) = decode(&|header| header.tiles.context_update_tile_id = 1);
        assert!(saved == last);
        let (saved, last) = decode(&|header| header.tiles.context_update_tile_id = 0);
        let start = Cdfs::new(parts.header.quant.base_q_idx);
        assert!(saved != last && saved != start);
        let (saved, _) = decode(&|header| header.disable_frame_end_update_cdf = true);
        assert!(saved == start);
    }
}
