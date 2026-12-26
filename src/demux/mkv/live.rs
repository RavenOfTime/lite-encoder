//! Reading a Matroska file that is still being written, from a pipe.
//!
//! The start of it, as far as it had come, was read as a file of its own: that
//! tells the tracks and where time 0 is. Here the blocks are taken one by one.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::time::Duration;

use super::super::source::{Headers, Listed};
use super::super::Source;
use super::clusters::{next_element, read_child, spread_laces, Damage, RawPacket, TOP_LEVEL};
use super::{child_body, file_element};
use crate::media::TrackId;
use crate::mux::ebml::id;
use crate::Error;

/// What turns the times in the file into those of the packets.
#[derive(Debug, Clone, Default)]
pub(super) struct Timing {
    /// Nanoseconds in a tick.
    pub(super) scale: u64,
    /// What each track's times are too late by.
    pub(super) delays: HashMap<u32, i64>,
    /// How long a frame of a track lasts, where that is known.
    pub(super) frames: HashMap<u32, u64>,
    /// How much later everything is than in the file, so that nothing is
    /// before 0.
    pub(super) shift: i64,
    /// Where the first cluster starts and, if it says so, the segment ends.
    pub(super) clusters: Option<Range<u64>>,
}

impl Timing {
    /// Learn from `packets`, whose times are settled, how long the frames of
    /// laced blocks are.
    pub(super) fn learn_frames(&mut self, packets: &[RawPacket]) {
        for pair in packets.windows(2) {
            let is_one_block = pair[0].track == pair[1].track && pair[1].lace.0 == 1;
            let length = u64::try_from(pair[1].time.saturating_sub(pair[0].time)).unwrap_or(0);
            if is_one_block && length > 0 {
                self.frames.entry(pair[0].track).or_insert(length);
            }
        }
    }
}

struct Cluster {
    end: Option<u64>,
    /// Its time, once that has come.
    base: Option<u64>,
}

pub(super) struct Live {
    timing: Timing,
    tracks: Vec<TrackId>,
    position: u64,
    end: u64,
    cluster: Option<Cluster>,
    ready: VecDeque<Listed>,
    pub(super) damage: Damage,
}

impl Live {
    pub(super) fn new(timing: Timing, tracks: Vec<TrackId>, source: &Source) -> Self {
        let clusters = timing.clusters.clone().unwrap_or(0..0);
        Live {
            timing,
            tracks,
            position: clusters.start,
            end: clusters.end.min(source.len()),
            cluster: None,
            ready: VecDeque::new(),
            damage: Damage::default(),
        }
    }

    pub(super) fn next(&mut self, source: &Source) -> Result<Option<Listed>, Error> {
        while self.ready.is_empty() {
            if self.position >= self.end || !source.reaches(self.position + 1)? {
                return Ok(None);
            }
            match self.step(source) {
                Ok(()) => {}
                Err(Error::Io(error)) => return Err(error.into()),
                Err(error) => {
                    let next = next_element(source, self.position + 1, self.end, false);
                    match next {
                        Some(next) => self.damage.lost(next - self.position, error),
                        None => self.damage.ends_early(),
                    }
                    self.cluster = None;
                    self.position = next.unwrap_or(self.end);
                }
            }
        }
        Ok(self.ready.pop_front())
    }

    /// Read one element, or go into a cluster or out of it.
    fn step(&mut self, source: &Source) -> Result<(), Error> {
        let mut file = Headers::new(source);
        let (eid, size, start) = file_element(&mut file, self.position)?;
        let Some(cluster) = &mut self.cluster else {
            if eid == id::CLUSTER {
                let end = size.map(|size| start.saturating_add(size));
                self.cluster = Some(Cluster { end, base: None });
                self.position = start;
            } else {
                self.position = child_body(size, start, self.end, "Segment")?.end;
            }
            return Ok(());
        };
        let is_over = match cluster.end {
            Some(end) => self.position >= end,
            None => TOP_LEVEL.contains(&eid),
        };
        if is_over {
            self.cluster = None;
            return Ok(());
        }
        let body = child_body(size, start, cluster.end.unwrap_or(self.end), "Cluster")?;
        if !source.reaches(body.end)? {
            return Err(Error::Demux("the input ends inside a block".into()));
        }
        let mut packets = Vec::new();
        read_child(&mut file, eid, &body, self.timing.scale, &mut cluster.base, &mut packets)?;
        spread_laces(&mut packets, &self.timing.frames)?;
        for raw in packets {
            let track = TrackId(raw.track);
            if !self.tracks.contains(&track) {
                continue;
            }
            let delay = self.timing.delays.get(&raw.track).copied().unwrap_or(0);
            let time = raw.time.saturating_sub(delay).saturating_add(self.timing.shift);
            self.ready.push_back(Listed {
                track,
                pts: Duration::from_nanos(u64::try_from(time).unwrap_or(0)),
                keyframe: raw.keyframe,
                bytes: raw.bytes,
            });
        }
        self.position = body.end;
        Ok(())
    }
}
