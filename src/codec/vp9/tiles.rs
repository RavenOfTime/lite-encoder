//! The tiles of a picture (spec 6.4), and parsing them on several threads.
//!
//! With backward adaptation (8.4) a picture's probabilities depend on
//! everything that was counted in the one before. So however many threads there
//! are, only one picture can be parsed at a time, and that is a quarter of the
//! decoding time at 4 Mbit/s and nearly half of it at 20 Mbit/s (measured at
//! 1920x1080). What helps are the tile columns. Nothing that is parsed in one
//! depends on another: contexts to the left and candidates for vectors stop at
//! the edge of the tile (6.4.2, 6.4.23), and each counts for itself.
//!
//! So a picture that others wait for puts its tile columns on the [`Board`].
//! Its own thread takes them off again one by one, and so does every thread
//! that would otherwise just wait for probabilities.
//!
//! # Why this cannot deadlock either
//!
//! Parsing waits for the blocks of the picture before, for vectors and segment
//! ids, and for nothing else. A thread only takes columns of pictures *before*
//! its own, or of its own once it stopped waiting. So whoever waits, waits for a
//! picture that comes earlier than the one it is working on, and that one is
//! either being worked on, or its columns are free and its own thread is waiting
//! for a picture that is earlier still. The first of them waits for nobody.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard, PoisonError};

use super::bits::BoolDecoder;
use super::parse::{tile_rows, Coefficients, ParseInputs, TileColumn};
use super::probs::{Counts, ProbContext};
use crate::codec::frame_threads::{BandWriter, Bands, Stop};
use crate::Error;

/// Everything the tiles of a picture are parsed from.
pub struct Tiles {
    pub inputs: ParseInputs,
    packet: Arc<[u8]>,
    /// Where each tile is in the packet, up to the first whose size is wrong.
    places: Vec<Range<usize>>,
    /// What is wrong with that one.
    broken: String,
}

impl Tiles {
    /// `place` is where they are in `packet`: all of the picture after its
    /// compressed header.
    pub fn new(inputs: ParseInputs, packet: Arc<[u8]>, place: Range<usize>) -> Self {
        let count = 1usize << (inputs.header.tile_cols_log2 + inputs.header.tile_rows_log2);
        let mut places = Vec::with_capacity(count);
        let mut broken = String::new();
        let mut at = place.start;
        while places.len() + 1 < count {
            let Some((size_bytes, after)) = packet[at..place.end].split_first_chunk::<4>() else {
                broken = "VP9 tile size is past the end of the frame".into();
                break;
            };
            let size = u32::from_be_bytes(*size_bytes) as usize;
            if size > after.len() {
                broken = format!("VP9 tile size {size} is past the end of the frame ({} bytes left)", after.len());
                break;
            }
            places.push(at + 4..at + 4 + size);
            at += 4 + size;
        }
        // The last tile has no size: it is all that is left.
        if places.len() + 1 == count {
            places.push(at..place.end);
        }
        Tiles { inputs, packet, places, broken }
    }

    /// Starts a tile. One without superblocks is started too: it is coded all
    /// the same (7.4.1).
    pub fn start(&self, tile_row: usize, column: usize) -> Result<BoolDecoder<'_>, Error> {
        match self.places.get((tile_row << self.inputs.header.tile_cols_log2) + column) {
            Some(place) => BoolDecoder::new(&self.packet[place.clone()]),
            None => Err(Error::Decode(self.broken.clone())),
        }
    }
}

/// A tile column that is still to be parsed, all of it at once.
pub struct ColumnJob {
    /// The number of its picture, in decoding order.
    pub picture: u64,
    pub index: usize,
    pub tiles: Arc<Tiles>,
    pub column: TileColumn,
    /// Where its coefficients go, one entry for each row of superblocks.
    pub coefs: Vec<Coefficients>,
    pub stop: Stop,
    /// To whoever waits for the result.
    pub parsed: mpsc::Sender<ParsedColumn>,
    /// Test hook.
    #[cfg(test)]
    pub panics: bool,
}

pub struct ParsedColumn {
    pub index: usize,
    pub coefs: Vec<Coefficients>,
    pub counts: Box<Counts>,
    /// The first error, and the tile row it is in.
    pub result: Result<(), (usize, Error)>,
}

impl ColumnJob {
    fn run(self) {
        let ColumnJob { index, tiles, mut column, mut coefs, stop, parsed, .. } = self;
        #[cfg(test)]
        assert!(!self.panics, "a test asked for this panic");
        let result = (0..1 << tiles.inputs.header.tile_rows_log2).try_for_each(|tile_row| {
            parse_tile(&tiles, tile_row, index, &mut column, &mut coefs, &stop).map_err(|error| (tile_row, error))
        });
        // Publishes the rows that are missing after an error.
        let counts = column.finish();
        // Nobody listens any more if the picture was given up.
        let _ = parsed.send(ParsedColumn { index, coefs, counts, result });
    }
}

fn parse_tile(
    tiles: &Tiles,
    tile_row: usize,
    index: usize,
    column: &mut TileColumn,
    coefs: &mut [Coefficients],
    stop: &Stop,
) -> Result<(), Error> {
    let mut decoder = tiles.start(tile_row, index)?;
    for sb_row in tile_rows(&tiles.inputs.header, tile_row) {
        stop.check()?;
        coefs[sb_row].clear();
        column.parse_row(&tiles.inputs, &mut decoder, sb_row, &mut coefs[sb_row])?;
    }
    Ok(())
}

/// The tile columns that a thread with nothing to do can parse, of all pictures
/// being decoded.
#[derive(Default)]
pub struct Board {
    columns: Mutex<VecDeque<ColumnJob>>,
    /// Told about new columns and about new probabilities.
    changed: Condvar,
}

impl Board {
    /// Parses the columns of `picture`, together with whoever comes to help,
    /// until none are left to take.
    pub fn parse(&self, picture: u64, columns: impl Iterator<Item = ColumnJob>) {
        let _taken_off = Posted { board: self, picture };
        self.lock().extend(columns);
        self.changed.notify_all();
        while let Some(column) = self.take(|number| number == picture) {
            column.run();
        }
    }

    /// The saved context that `picture` starts from. Until it is there, this
    /// thread parses columns of earlier pictures: one of them has to be
    /// finished first.
    pub fn context<'a>(&self, context: &'a SavedContext, picture: u64) -> &'a ProbContext {
        loop {
            if let Some(probs) = context.get(0) {
                return probs;
            }
            if let Some(column) = self.take(|number| number < picture) {
                column.run();
                continue;
            }
            let columns = self.lock();
            // Looked at again now that nobody can change either unnoticed.
            if context.get(0).is_none() && !columns.iter().any(|column| column.picture < picture) {
                drop(self.changed.wait(columns).unwrap_or_else(PoisonError::into_inner));
            }
        }
    }

    /// The first column of the earliest picture that `wanted` agrees to.
    fn take(&self, wanted: impl Fn(u64) -> bool) -> Option<ColumnJob> {
        let mut columns = self.lock();
        let candidates = columns.iter().enumerate().filter(|(_, column)| wanted(column.picture));
        let (at, _) = candidates.min_by_key(|(_, column)| column.picture)?;
        columns.remove(at)
    }

    fn wake_all(&self) {
        // Whoever is about to wait has the lock until it does.
        drop(self.lock());
        self.changed.notify_all();
    }

    /// No column is parsed while the list is locked, so a panic cannot leave it
    /// half changed.
    fn lock(&self) -> MutexGuard<'_, VecDeque<ColumnJob>> {
        self.columns.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The columns of a picture that are still on the board. When its thread
/// panics nobody may be left to take them, so dropping this does: that
/// publishes their blocks as blank ones, for the pictures that wait for those.
struct Posted<'a> {
    board: &'a Board,
    picture: u64,
}

impl Drop for Posted<'_> {
    fn drop(&mut self) {
        while let Some(column) = self.board.take(|number| number == self.picture) {
            drop(column);
        }
    }
}

/// A saved probability context: a single band, since it is there once the
/// picture that saves it is parsed.
pub type SavedContext = Arc<Bands<ProbContext>>;

/// A saved context with the default probabilities.
pub fn default_context() -> SavedContext {
    // Dropping its writer publishes them.
    Bands::new(1, Arc::default(), |_| ProbContext::default()).0
}

/// Publishes a saved context. Dropping it does so too, with the default
/// probabilities. Either way whoever waits at the board hears of it.
pub struct ContextWriter {
    writer: Option<BandWriter<ProbContext>>,
    board: Arc<Board>,
}

impl ContextWriter {
    /// A context that nothing was saved in yet, and its writer.
    pub fn new(board: &Arc<Board>) -> (SavedContext, Self) {
        let (context, writer) = Bands::new(1, Arc::default(), |_| ProbContext::default());
        (context, Self { writer: Some(writer), board: Arc::clone(board) })
    }

    pub fn publish(mut self, probs: ProbContext) {
        if let Some(writer) = &mut self.writer {
            writer.publish(probs);
        }
    }
}

impl Drop for ContextWriter {
    fn drop(&mut self) {
        self.writer = None;
        self.board.wake_all();
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::mpsc::{Receiver, RecvTimeoutError};
    use std::time::Duration;

    use super::super::header::{CompressedHeader, ReferenceMode};
    use super::super::modes::ModeMap;
    use super::super::parse::tile_column;
    use super::super::Vp9Decoder;
    use super::*;
    use crate::demux::ivf::IvfReader;
    use crate::demux::Demuxer;

    /// The first tile column of a picture with this number, its blocks, and
    /// where its result will come. Its tiles are missing, so that is an error.
    fn column(picture: u64) -> (ColumnJob, ModeMap, Receiver<ParsedColumn>) {
        let file: &[u8] = include_bytes!("../../../tests/fixtures/vp9-tiles-1032x144.ivf");
        let mut decoder = Vp9Decoder::new();
        decoder.decode(&IvfReader::new(file).unwrap().read_packet().unwrap().unwrap().data).unwrap();
        let header = Arc::new(decoder.headers()[0].clone());
        let columns = std::iter::once(tile_column(&header, 0));
        let (modes, mut writers) = ModeMap::new(header.mi_rows() as usize, columns, &Arc::default());
        let inputs = ParseInputs {
            header: Arc::clone(&header),
            compressed: CompressedHeader { tx_mode: 0, reference_mode: ReferenceMode::Single },
            probs: ProbContext::default(),
            usable_references: [false; 3],
            prev_modes: None,
            prev_segments: None,
        };
        let (parsed, results) = mpsc::channel();
        let job = ColumnJob {
            picture,
            index: 0,
            tiles: Arc::new(Tiles::new(inputs, Arc::new([]), 0..0)),
            column: TileColumn::new(&header, 0, modes.clone(), writers.remove(0)),
            coefs: Vec::new(),
            stop: Stop::default(),
            parsed,
            panics: false,
        };
        (job, modes, results)
    }

    /// Helping with a later picture could mean to wait for this one.
    #[test]
    fn only_earlier_pictures_are_helped() {
        let board = Arc::new(Board::default());
        let (context, writer) = ContextWriter::new(&board);
        let ((earlier, _, earlier_result), (later, _, later_result)) = (column(2), column(4));
        board.lock().extend([later, earlier]);
        std::thread::scope(|scope| {
            scope.spawn(|| board.context(&context, 3));
            assert!(earlier_result.recv().unwrap().result.is_err());
            // There is no telling when it would, so this gives it some time.
            let nothing = later_result.recv_timeout(Duration::from_millis(100));
            assert_eq!(nothing.err(), Some(RecvTimeoutError::Timeout));
            drop(writer);
        });
        assert_eq!(board.lock().len(), 1);
    }

    /// Whoever waits for the blocks of a picture gets them, even if a panic
    /// ended it with columns left that nobody took.
    #[test]
    fn a_panic_leaves_no_columns_behind() {
        let board = Board::default();
        let ((mut first, ..), (second, modes, _result)) = (column(5), column(5));
        first.panics = true;
        catch_unwind(AssertUnwindSafe(|| board.parse(5, [first, second].into_iter()))).unwrap_err();
        assert!(board.lock().is_empty());
        assert_eq!(modes.row(0, 0).blocks.len(), 1, "a blank row");
    }
}
