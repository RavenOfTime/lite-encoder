//! Where a demuxer gets its bytes: from a buffer, from a file of which it
//! reads only what it needs, or from a pipe as they come.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;

use super::PacketInfo;
use crate::media::{Packet, TrackId};
use crate::Error;

/// The bytes of a whole input. Copies of it share the buffer or the file.
#[derive(Debug, Clone)]
pub struct Source {
    place: Place,
    length: u64,
}

#[derive(Debug, Clone)]
enum Place {
    Memory(Bytes),
    /// A file has one position, which every reader moves.
    File(Arc<Mutex<File>>),
    Pipe(Arc<Mutex<Flow>>),
}

/// The length of a source whose end nobody knows yet. Far enough from the
/// largest number that sums with it don't overflow.
const ENDLESS: u64 = 1 << 62;

impl From<Bytes> for Source {
    fn from(data: Bytes) -> Self {
        Source { length: data.len() as u64, place: Place::Memory(data) }
    }
}

/// Whether `file` is one on a disk, which has a length and can be read from
/// any place, and not a pipe or a device.
pub fn is_plain_file(file: &File) -> std::io::Result<bool> {
    let about = file.metadata()?;
    // Windows calls a pipe a file too, as long as what waits in it, and even
    // seems to go to another place in it. But nobody ever wrote it at a time.
    #[cfg(windows)]
    if std::os::windows::fs::MetadataExt::last_write_time(&about) == 0 {
        return Ok(false);
    }
    Ok(about.is_file())
}

impl Source {
    /// The file at `path`. What isn't a plain file can only be read once and in
    /// order, so all of it is read into memory; [`Pipe`] can do without that.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::from_file(File::open(path)?)
    }

    /// What `file` holds; see [`Self::open`].
    pub fn from_file(mut file: File) -> std::io::Result<Self> {
        if is_plain_file(&file)? {
            return Ok(Source {
                length: file.metadata()?.len(),
                place: Place::File(Arc::new(Mutex::new(file))),
            });
        }
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        Ok(Bytes::from(data).into())
    }

    /// How many bytes there are. A file that grows later keeps the length it
    /// had when it was opened. For a pipe that is still open it is a number no
    /// input reaches.
    pub fn len(&self) -> u64 {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Whether there are at least `end` bytes. A pipe is read up to there to
    /// find out.
    pub(super) fn reaches(&self, end: u64) -> Result<bool, Error> {
        match &self.place {
            Place::Pipe(flow) => Ok(lock(flow).fill(end)?),
            _ => Ok(end <= self.length),
        }
    }

    /// What has come through a pipe so far, `None` for anything else. All there
    /// is to go by for what has to be known before the first packet.
    pub(super) fn start_of_pipe(&self) -> Option<Source> {
        match &self.place {
            Place::Pipe(flow) => Some(Bytes::copy_from_slice(&lock(flow).data).into()),
            _ => None,
        }
    }

    /// Whether all of it is in memory, so that reading costs nothing.
    pub(super) fn is_in_memory(&self) -> bool {
        matches!(self.place, Place::Memory(_))
    }

    /// The bytes in `range`: a slice of the buffer, or read from the file. It
    /// is an error if they aren't all there.
    pub fn read(&self, range: Range<u64>) -> Result<Bytes, Error> {
        self.check(&range)?;
        match &self.place {
            // Both fit, since the length of the buffer does.
            Place::Memory(data) => Ok(data.slice(range.start as usize..range.end as usize)),
            Place::File(file) => {
                let length = range.end - range.start;
                let room = usize::try_from(length)
                    .map_err(|_| Error::Demux("a part of the file is too large".into()))?;
                let mut data = Vec::with_capacity(room);
                let mut file = file.lock().unwrap_or_else(PoisonError::into_inner);
                file.seek(SeekFrom::Start(range.start))?;
                (&mut *file).take(length).read_to_end(&mut data)?;
                if data.len() < room {
                    return Err(Error::Demux("the file became shorter while it was read".into()));
                }
                Ok(data.into())
            }
            Place::Pipe(flow) => {
                let mut flow = lock(flow);
                if !flow.fill(range.end)? {
                    return Err(past_the_end(&range, flow.end()));
                }
                flow.copy(range)
            }
        }
    }

    fn check(&self, range: &Range<u64>) -> Result<(), Error> {
        if range.start > range.end || range.end > self.length {
            return Err(past_the_end(range, self.length));
        }
        Ok(())
    }

    /// At most `most` bytes from `start` on, fewer at the end of the input.
    pub fn read_up_to(&self, start: u64, most: u64) -> Result<Bytes, Error> {
        self.read_some(start, most, most)
    }

    /// At most `most` bytes from `start` on, and fewer than `least` only at the
    /// end of the input. From a pipe come no more than those that don't have to
    /// be waited for.
    pub(super) fn read_some(&self, start: u64, least: u64, most: u64) -> Result<Bytes, Error> {
        if let Place::Pipe(flow) = &self.place {
            let mut flow = lock(flow);
            flow.fill(start.saturating_add(least))?;
            let end = start.saturating_add(most).min(flow.end());
            return flow.copy(start.min(end)..end);
        }
        let start = start.min(self.length);
        self.read(start..start.saturating_add(most).min(self.length))
    }

    /// Reads from the start on.
    pub(super) fn reader(&self) -> SourceReader<'_> {
        SourceReader { source: self, position: 0 }
    }

    /// Everything.
    pub fn read_all(&self) -> Result<Bytes, Error> {
        self.read(0..self.length)
    }
}

fn past_the_end(range: &Range<u64>, end: u64) -> Error {
    let Range { start, end: to } = range;
    Error::Demux(format!("bytes {start} to {to} are past the end of the input at {end}"))
}

/// An input that can only be read once and in order, and may go on for as long
/// as somebody writes into it: a pipe, a socket, a named FIFO.
///
/// What a demuxer has to know before its first packet it finds out from
/// [`Self::start`]. Then it reads [`Self::go_on`], and after [`Self::forget`]
/// the memory that takes no longer grows. That works for [`TsDemuxer`],
/// [`FlvDemuxer`], [`MkvDemuxer`], [`WavDemuxer`] and [`RawVideoDemuxer`]; the
/// others need [`Self::whole`].
///
/// [`TsDemuxer`]: super::TsDemuxer
/// [`FlvDemuxer`]: super::FlvDemuxer
/// [`MkvDemuxer`]: super::MkvDemuxer
/// [`WavDemuxer`]: super::WavDemuxer
/// [`RawVideoDemuxer`]: super::RawVideoDemuxer
#[derive(Debug)]
pub struct Pipe(Arc<Mutex<Flow>>);

impl Pipe {
    pub fn new(input: impl Read + Send + 'static) -> Self {
        Pipe(Arc::new(Mutex::new(Flow {
            input: Box::new(input),
            before: 0,
            data: Vec::new(),
            has_ended: false,
            forgets: false,
        })))
    }

    /// What has come so far, as an input of its own. That is at least `least`
    /// bytes, unless the pipe ends before.
    pub fn start(&self, least: u64) -> std::io::Result<Source> {
        let mut flow = lock(&self.0);
        flow.fill(least)?;
        Ok(Bytes::copy_from_slice(&flow.data).into())
    }

    /// Whether what has come so far is all.
    pub fn has_ended(&self) -> bool {
        lock(&self.0).has_ended
    }

    /// Everything, which is read as it is asked for.
    pub fn go_on(&self) -> Source {
        Source { place: Place::Pipe(self.0.clone()), length: ENDLESS }
    }

    /// From now on keep only what was read last. A demuxer that wants to look at
    /// the start again gets an error.
    pub fn forget(&self) {
        lock(&self.0).forgets = true;
    }

    /// Wait for the end, and keep everything in memory.
    pub fn whole(self) -> std::io::Result<Source> {
        let mut flow = lock(&self.0);
        flow.fill(u64::MAX)?;
        Ok(Bytes::from(std::mem::take(&mut flow.data)).into())
    }
}

/// What came through a pipe.
struct Flow {
    input: Box<dyn Read + Send>,
    /// How many bytes were in front of `data` and are forgotten.
    before: u64,
    data: Vec<u8>,
    has_ended: bool,
    forgets: bool,
}

impl std::fmt::Debug for Flow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Flow({}..{})", self.before, self.end())
    }
}

fn lock(flow: &Mutex<Flow>) -> std::sync::MutexGuard<'_, Flow> {
    flow.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Flow {
    /// How far back a demuxer looks once it reads packets.
    const KEPT: u64 = 1 << 20;
    /// How much is asked for at once. A pipe gives what it has.
    const PIECE: usize = 1 << 16;

    fn end(&self) -> u64 {
        self.before + self.data.len() as u64
    }

    /// Read until there are `end` bytes. `false` if the input ends before.
    fn fill(&mut self, end: u64) -> std::io::Result<bool> {
        while self.end() < end && !self.has_ended {
            let length = self.data.len();
            self.data.resize(length + Self::PIECE, 0);
            let result = self.input.read(&mut self.data[length..]);
            self.data.truncate(length + *result.as_ref().unwrap_or(&0));
            match result {
                Ok(count) => self.has_ended = count == 0,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(self.end() >= end)
    }

    /// The bytes in `range`, all of which have come.
    fn copy(&mut self, range: Range<u64>) -> Result<Bytes, Error> {
        let Some(start) = range.start.checked_sub(self.before) else {
            return Err(Error::Demux("a pipe cannot be read once more from its start".into()));
        };
        let end = start + (range.end - range.start);
        // Both fit, since the length of the buffer does.
        let data = Bytes::copy_from_slice(&self.data[start as usize..end as usize]);
        // Moving the rest to the front costs less than what was read since.
        let old = start.saturating_sub(Self::KEPT);
        if self.forgets && old > self.data.len() as u64 / 2 {
            self.data.drain(..old as usize);
            self.before += old;
        }
        Ok(data)
    }
}

/// Reads a [`Source`] from its start to its end.
pub(super) struct SourceReader<'a> {
    source: &'a Source,
    pub(super) position: u64,
}

impl Read for SourceReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let data = self.source.read_up_to(self.position, buffer.len() as u64).map_err(|error| {
            match error {
                Error::Io(error) => error,
                error => std::io::Error::other(error),
            }
        })?;
        buffer[..data.len()].copy_from_slice(&data);
        self.position += data.len() as u64;
        Ok(data.len())
    }
}

/// A packet whose bytes have not been read yet.
#[derive(Debug, Clone)]
pub(super) struct Listed {
    pub(super) track: TrackId,
    pub(super) pts: Duration,
    pub(super) keyframe: bool,
    pub(super) bytes: Range<u64>,
}

impl Listed {
    pub(super) fn info(&self) -> PacketInfo {
        let &Listed { track, pts, keyframe, ref bytes } = self;
        PacketInfo { track, pts, keyframe, size: bytes.end - bytes.start }
    }

    pub(super) fn read(self, source: &Source) -> Result<Packet, Error> {
        self.read_if(source, &mut |_| true)
    }

    /// The packet, without its bytes if `wants` turns it down. It is an error
    /// all the same if they aren't there.
    pub(super) fn read_if(
        self,
        source: &Source,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Packet, Error> {
        let info = self.info();
        let Listed { track, pts, keyframe, bytes } = self;
        source.check(&bytes)?;
        let is_wanted = wants(&info);
        let data = if is_wanted { source.read(bytes)? } else { Bytes::new() };
        Ok(Packet { track, pts, keyframe, data })
    }
}

/// Looks at headers all over a [`Source`]. Those close to each other cost one
/// reading of the file.
pub(super) struct Headers<'a> {
    source: &'a Source,
    start: u64,
    data: Bytes,
}

impl<'a> Headers<'a> {
    /// What is read at once. Large enough for some packets of sound, and
    /// small next to a picture, whose bytes aren't wanted here.
    const PIECE: u64 = 4096;

    pub(super) fn new(source: &'a Source) -> Self {
        Headers { source, start: 0, data: Bytes::new() }
    }

    /// At most `most` bytes from `at` on, fewer at the end of the input.
    pub(super) fn at(&mut self, at: u64, most: usize) -> Result<&[u8], Error> {
        let end = at.saturating_add(most as u64).min(self.source.len());
        let is_here = at >= self.start && end <= self.start + self.data.len() as u64;
        if !is_here {
            let most = most as u64;
            self.data = self.source.read_some(at, most, Self::PIECE.max(most))?;
            self.start = at.min(self.source.len());
        }
        let from = at.saturating_sub(self.start).min(self.data.len() as u64) as usize;
        let rest = &self.data[from..];
        Ok(&rest[..rest.len().min(most)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same bytes in memory and in a file.
    fn both(name: &str, data: &[u8]) -> [Source; 2] {
        let path = std::env::temp_dir().join(format!("source-{}-{name}", std::process::id()));
        std::fs::write(&path, data).unwrap();
        let file = Source::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(file.place, Place::File(_)));
        [Bytes::copy_from_slice(data).into(), file]
    }

    #[test]
    fn a_file_gives_the_same_as_a_buffer() {
        let data: Vec<u8> = (0..10_000u32).map(|i| (i * 7 / 3) as u8).collect();
        for source in both("same", &data) {
            assert_eq!(source.len(), 10_000);
            assert_eq!(source.read_all().unwrap(), data);
            assert_eq!(source.read(9_990..10_000).unwrap(), data[9_990..]);
            assert_eq!(source.read(5..5).unwrap(), data[..0]);
            assert_eq!(source.read(100..200).unwrap(), data[100..200]);
            assert_eq!(source.read_up_to(9_999, 50).unwrap(), data[9_999..]);
            assert_eq!(source.read_up_to(20_000, 50).unwrap(), data[..0]);
            assert!(source.read(9_990..10_001).is_err());
            assert!(source.read(u64::MAX - 1..u64::MAX).is_err());
            #[allow(clippy::reversed_empty_ranges)]
            let reversed = 7..5;
            assert!(source.read(reversed).is_err());
        }
    }

    /// Gives a few bytes at a time, as a pipe does.
    struct Drops(Vec<u8>, usize);

    impl Read for Drops {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let count = buffer.len().min(700).min(self.0.len() - self.1);
            buffer[..count].copy_from_slice(&self.0[self.1..self.1 + count]);
            self.1 += count;
            Ok(count)
        }
    }

    #[test]
    fn a_pipe_is_read_as_it_comes() {
        let data: Vec<u8> = (0..5_000_000u32).map(|i| (i * 7 / 3) as u8).collect();
        let pipe = Pipe::new(Drops(data.clone(), 0));
        let start = pipe.start(1_000).unwrap();
        assert_eq!(start.read_all().unwrap(), data[..1_400]);
        assert!(!pipe.has_ended());
        let source = pipe.go_on();
        assert_eq!(source.start_of_pipe().unwrap().len(), 1_400);
        assert_eq!(source.read(0..10).unwrap(), data[..10]);
        // No more than what is there, but at least what is needed.
        assert_eq!(source.read_some(0, 1, 9_000).unwrap(), data[..1_400]);
        assert_eq!(source.read_some(1_000, 500, 9_000).unwrap(), data[1_000..2_100]);
        assert_eq!(source.read_up_to(10, 9_000).unwrap(), data[10..9_010]);
        pipe.forget();
        for at in (0..4_999_000).step_by(1_000) {
            assert_eq!(source.read(at as u64..at as u64 + 1_000).unwrap(), data[at..at + 1_000]);
        }
        assert!(lock(&pipe.0).data.len() < 3 << 20);
        assert_eq!(source.read(4_000_000..4_000_010).unwrap(), data[4_000_000..4_000_010]);
        assert!(source.read(0..10).is_err());
        assert!(source.reaches(5_000_000).unwrap());
        assert!(!source.reaches(5_000_001).unwrap());
        assert!(source.read(4_999_999..5_000_001).is_err());
        assert_eq!(source.read_up_to(4_999_990, 50).unwrap(), data[4_999_990..]);
        assert!(source.read_up_to(6_000_000, 50).unwrap().is_empty());
        assert!(pipe.has_ended());

        let pipe = Pipe::new(Drops(data.clone(), 0));
        pipe.start(1).unwrap();
        assert_eq!(pipe.whole().unwrap().read_all().unwrap(), data);
    }

    #[test]
    fn headers_are_found_forwards_and_backwards() {
        let data: Vec<u8> = (0..20_000u32).map(|i| (i / 5) as u8).collect();
        for source in both("headers", &data) {
            let mut headers = Headers::new(&source);
            for at in [0, 4_090, 4_096, 12_345, 3, 19_990, 19_999, 0] {
                let end = (at + 16).min(data.len());
                assert_eq!(headers.at(at as u64, 16).unwrap(), &data[at..end], "at {at}");
            }
            assert_eq!(headers.at(1, 9_000).unwrap(), &data[1..9_001]);
            assert!(headers.at(20_000, 16).unwrap().is_empty());
            assert!(headers.at(u64::MAX, 16).unwrap().is_empty());
        }
    }

    #[test]
    fn a_file_that_became_shorter_is_an_error() {
        let path = std::env::temp_dir().join(format!("source-{}-shorter", std::process::id()));
        std::fs::write(&path, [1; 100]).unwrap();
        let source = Source::open(&path).unwrap();
        File::options().write(true).open(&path).unwrap().set_len(50).unwrap();
        assert_eq!(source.read(0..50).unwrap().len(), 50);
        assert!(source.read(40..60).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
