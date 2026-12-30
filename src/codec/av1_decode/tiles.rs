//! Parsing all tiles of a frame.
//!
//! Tiles know nothing of each other, so several threads can parse them at the
//! same time. That matters more than it seems: a picture can only be parsed
//! once the one that its CDFs come from is, and with enough threads this chain
//! is what everything else waits for.
//!
//! A thread is only started for a turn that nobody uses (see [`Turns`]), so a
//! decoder that is busy with other pictures parses tile after tile.

use std::iter::{Enumerate, Zip};
use std::panic::resume_unwind;
use std::slice::{Iter, IterMut};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, Scope, ScopedJoinHandle};

use super::cdf::Cdfs;
use super::frame::Frame;
use super::header::FrameHeader;
use super::inter::References;
use super::records::Records;
use super::sequence::SequenceHeader;
use super::tile::{TileDecoder, Work};
use super::turns::Turns;
use crate::codec::frame_threads::{Stash, Stop};
use crate::Error;

/// What the tiles of a frame are parsed from.
pub struct Tiles<'a> {
    pub seq: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// Nothing in an intra frame.
    pub refs: &'a References,
    /// The CDFs every tile starts with.
    pub cdfs: &'a Cdfs,
    /// The data of each tile.
    pub data: &'a [Vec<u8>],
    pub stop: &'a Stop,
}

/// Where one thread parses tiles, one after the other. It lives on from
/// picture to picture.
#[derive(Default)]
pub struct Desk {
    pub frame: Frame,
    work: Work,
    /// Those of the current tile.
    pub cdfs: Box<Cdfs>,
    /// The tiles that are in `frame`.
    numbers: Vec<usize>,
}

/// An error, and the tile it is in.
type Failure = (usize, Error);

/// Tiles: number, data and where the records go.
type Queue<'a> = Enumerate<Zip<Iter<'a, Vec<u8>>, IterMut<'a, Records>>>;

/// What the threads share.
struct Room<'a> {
    tiles: &'a Tiles<'a>,
    /// The tiles nobody has started with.
    left: Mutex<Queue<'a>>,
    /// The CDFs for later frames, if they come from a tile.
    saved: Mutex<&'a mut Cdfs>,
    desks: &'a Stash<Desk>,
}

/// Nothing is half changed after a panic, which ends the picture anyway.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Tiles<'_> {
    /// Parses all tiles into the frame at `desk` and into `records`, with the
    /// help of threads that work at `desks`. `saved` gets the CDFs that later
    /// frames start with, unless those are the ones that this frame did.
    ///
    /// The result is the same however many help, also which error it is.
    pub fn parse(
        &self,
        desk: &mut Desk,
        records: &mut Vec<Records>,
        saved: &mut Cdfs,
        desks: &Stash<Desk>,
        turns: &Turns,
    ) -> Result<(), Error> {
        records.resize_with(self.data.len().max(records.len()), Records::default);
        let left = Mutex::new(self.data.iter().zip(records).enumerate());
        let room = Room { tiles: self, left, saved: Mutex::new(saved), desks };
        let mut failures = Vec::new();
        std::thread::scope(|scope| {
            let mut helpers = Vec::new();
            desk.start(self);
            let own = room.work(desk, || {
                // One of the tiles is for this thread.
                for _ in 1..lock(&room.left).len() {
                    let Some(helper) = room.helper(scope, turns) else { break };
                    helpers.push(helper);
                }
            });
            failures.extend(own.err());
            if helpers.is_empty() {
                return;
            }
            let join = || helpers.into_iter().map(ScopedJoinHandle::join).collect::<Vec<_>>();
            for helper in turns.pause(join) {
                let (part, result) = helper.unwrap_or_else(|panic| resume_unwind(panic));
                failures.extend(result.err());
                if failures.is_empty() {
                    self.add(&mut desk.frame, &part);
                }
                desks.put(part);
            }
        });
        // All tiles before one with an error were started before it, so the
        // first error is always the same one.
        match failures.into_iter().min_by_key(|(number, _)| *number) {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }

    /// Adds what someone else has parsed.
    fn add(&self, frame: &mut Frame, part: &Desk) {
        let places = part.numbers.iter().map(|&number| self.header.tiles.place(number));
        frame.add_tiles(&part.frame, places);
    }
}

impl Desk {
    fn start(&mut self, tiles: &Tiles) {
        self.frame.start(tiles.seq, tiles.header);
        self.work.start(tiles.header, tiles.seq.planes());
        self.numbers.clear();
    }
}

impl Room<'_> {
    /// Parses one tile after the other until none is left, and calls `before`
    /// before each.
    fn work(&self, desk: &mut Desk, mut before: impl FnMut()) -> Result<(), Failure> {
        loop {
            before();
            if !self.next_tile(desk)? {
                return Ok(());
            }
        }
    }

    /// Parses the next tile, unless there is none.
    fn next_tile(&self, desk: &mut Desk) -> Result<bool, Failure> {
        let next = lock(&self.left).next();
        let Some((number, (data, records))) = next else { return Ok(false) };
        let &Tiles { seq, header, refs, cdfs: start, stop, .. } = self.tiles;
        let Desk { frame, work, cdfs, numbers } = desk;
        numbers.push(number);
        (**cdfs).clone_from(start);
        TileDecoder::new(seq, header, frame, records, work, cdfs, refs, number, data)
            .decode(stop)
            .map_err(|error| {
                // Nobody needs the others now.
                lock(&self.left).by_ref().for_each(drop);
                (number, error)
            })?;
        let tiles = &header.tiles;
        if number == tiles.context_update_tile_id && !header.disable_frame_end_update_cdf {
            lock(&self.saved).clone_from(cdfs);
        }
        Ok(true)
    }

    /// Starts a thread that helps, if there is a turn for it.
    fn helper<'scope>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        turns: &'scope Turns,
    ) -> Option<ScopedJoinHandle<'scope, (Desk, Result<(), Failure>)>> {
        let turn = turns.spare()?;
        let work = move || {
            let _turn = turn;
            let mut desk = self.desks.take().unwrap_or_default();
            desk.start(self.tiles);
            let result = self.work(&mut desk, || ());
            (desk, result)
        };
        // If the system has no thread for us, the others do its work.
        Builder::new().name("tile".into()).spawn_scoped(scope, work).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{self, Parts};
    use super::*;

    const RANDOM: [&[u8]; 3] = [
        include_bytes!("../../../tests/fixtures/av1-random/400-12bit-130x64.ivf"),
        include_bytes!("../../../tests/fixtures/av1-random/420-10bit-33x90-b.ivf"),
        include_bytes!("../../../tests/fixtures/av1-random/444-8bit-33x130.ivf"),
    ];

    /// Hands `test` the tiles of a frame.
    fn with_tiles<T>(parts: &Parts, header: &FrameHeader, test: impl FnOnce(&Tiles) -> T) -> T {
        test(&Tiles {
            seq: &parts.seq,
            header,
            refs: &References::default(),
            cdfs: &Cdfs::new(header.quant.base_q_idx),
            data: &parts.tiles,
            stop: &Stop::default(),
        })
    }

    /// What came out of parsing a frame.
    struct Parsed {
        frame: Frame,
        records: Vec<Records>,
        saved: Box<Cdfs>,
        result: Result<(), String>,
        /// How many of the tiles others have parsed.
        helped: usize,
    }

    /// Parses a frame with as many turns as `turns` says.
    fn parse(parts: &Parts, header: &FrameHeader, turns: usize) -> Parsed {
        let (mut desk, mut records, mut saved) = (Desk::default(), Vec::new(), Box::default());
        let (turns, desks) = (Turns::new(turns), Stash::default());
        let result = with_tiles(parts, header, |tiles| {
            turns.work(|| tiles.parse(&mut desk, &mut records, &mut saved, &desks, &turns))
        });
        let result = result.map_err(|error| error.to_string());
        let helped = std::iter::from_fn(|| desks.take()).map(|desk| desk.numbers.len()).sum();
        Parsed { frame: desk.frame, records, saved, result, helped }
    }

    /// Everything a frame knows of its blocks.
    fn assert_same(frame: &Frame, other: &Frame) {
        assert_eq!(frame.blocks.len(), other.blocks.len());
        for row in 0..frame.mi_rows {
            let (own, others) = (frame.block_numbers(row), other.block_numbers(row));
            for col in 0..frame.mi_cols {
                assert_eq!(frame.block(row, col), other.block(row, col), "row {row}, column {col}");
                // The blocks have other numbers but the same borders.
                let is_new = |numbers: &[u32]| col == 0 || numbers[col] != numbers[col - 1];
                assert_eq!(is_new(own), is_new(others), "row {row}, column {col}");
            }
        }
        for row in (0..frame.mi_rows).step_by(2) {
            assert_eq!(frame.coded_blocks(row), other.coded_blocks(row), "row {row}");
        }
        assert_eq!(frame.tx_sizes, other.tx_sizes);
        assert_eq!(frame.segment_ids, other.segment_ids);
        assert_eq!(frame.cdef_idx, other.cdef_idx);
        for (own, others) in frame.restoration.iter().zip(&other.restoration) {
            assert_eq!(own.units, others.units);
        }
    }

    /// Two that parse a tile in turn, each into a frame of its own.
    #[test]
    fn it_does_not_matter_who_parses_a_tile() {
        let (mut segments, mut cdef, mut restored) = (0, 0, 0);
        for file in RANDOM.into_iter().chain([testing::GRAIN]) {
            let parts = testing::first_frame(file);
            let count = parts.tiles.len();
            assert!(count > 1);
            for (last, first) in [(0, 0), (count - 1, 0), (0, 1), (count - 1, 1)] {
                let mut header = (*parts.header).clone();
                header.tiles.context_update_tile_id = last;
                header.disable_frame_end_update_cdf = false;
                let alone = parse(&parts, &header, 1);
                assert_eq!((&alone.result, alone.helped), (&Ok(()), 0));
                let mut records: Vec<_> = (0..count).map(|_| Records::default()).collect();
                let mut saved = Cdfs::new(0);
                let mut two = [Desk::default(), Desk::default()];
                with_tiles(&parts, &header, |tiles| {
                    two.iter_mut().for_each(|desk| desk.start(tiles));
                    let left = Mutex::new(tiles.data.iter().zip(&mut records).enumerate());
                    let desks = &Stash::default();
                    let room = Room { tiles, left, saved: Mutex::new(&mut saved), desks };
                    let mut turn = first;
                    while room.next_tile(&mut two[turn % 2]).ok().unwrap() {
                        turn += 1;
                    }
                    let [own, others] = &mut two;
                    assert!(!own.numbers.is_empty() && !others.numbers.is_empty());
                    tiles.add(&mut own.frame, others);
                });
                let (frame, other) = (&two[0].frame, &alone.frame);
                assert_same(frame, other);
                assert!(saved == alone.saved && saved != Cdfs::new(header.quant.base_q_idx));
                for (own, others) in records.iter().zip(&alone.records) {
                    assert_eq!(own.blocks.len(), others.blocks.len());
                    assert_eq!(own.coefficient_count(), others.coefficient_count());
                }
                segments += usize::from(frame.segment_ids.iter().any(|id| *id > 0));
                cdef += usize::from(frame.cdef_idx.iter().any(|index| *index > 0));
                let mut units = frame.restoration.iter().flat_map(|plane| &plane.units);
                restored += usize::from(units.any(|unit| *unit != Default::default()));
            }
        }
        assert!(segments > 0 && cdef > 0 && restored > 0, "{segments} {cdef} {restored}");
    }

    /// The same frame, parsed again until a thread was there in time to help.
    fn parse_with_help(parts: &Parts) -> Parsed {
        let mut parsed = (0..20_000).map(|_| parse(parts, &parts.header, 8));
        parsed.find(|parsed| parsed.helped > 0).expect("a thread that helps")
    }

    #[test]
    fn threads_help_if_there_are_turns_for_them() {
        let parts = testing::first_frame(testing::GRAIN);
        let alone = parse(&parts, &parts.header, 1);
        assert_eq!((alone.result, alone.helped), (Ok(()), 0));
        let helped = parse_with_help(&parts);
        assert_eq!((helped.result, helped.helped), (Ok(()), 1));
        assert_same(&helped.frame, &alone.frame);
    }

    /// The second tile fails at its start and the first one at its end.
    #[test]
    fn the_error_of_the_first_tile_counts() {
        let mut parts = testing::first_frame(testing::GRAIN);
        let whole = parts.tiles[0].clone();
        parts.tiles[1].truncate(4);
        let second = parse(&parts, &parts.header, 1).result;
        parts.tiles[0].push(1);
        let first = parse(&parts, &parts.header, 1).result;
        assert!(first.is_err() && second.is_err() && first != second, "{first:?} {second:?}");
        assert_eq!(parse_with_help(&parts).result, first);
        parts.tiles[0] = whole;
        assert_eq!(parse_with_help(&parts).result, second);
    }
}
