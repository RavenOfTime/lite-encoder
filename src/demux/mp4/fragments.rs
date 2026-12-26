//! Movie fragments: the samples a `moof` box adds to the tracks in `moov`.
//!
//! A recording or a stream that can't know its length up front writes a
//! `moov` with empty or short tables, then a `moof` and an `mdat` for every
//! few seconds (ISO/IEC 14496-12, section 8.8). Each `moof` holds a `traf`
//! per track, with `trun` boxes that list samples. What a `trun` leaves out
//! comes from the `traf`'s `tfhd`, and what that leaves out from the track's
//! `trex` in `moov`.
//!
//! A recording that was cut off ends in a fragment that isn't whole. Its
//! whole samples are kept and reading stops there. Damage with a good
//! fragment after it is an error instead, since samples would be missing from
//! the middle.

use crate::Error;

use super::{all_boxes, box_header, find_box, read_box, u32_at, u64_at, SkippedTrack};
use super::{Headers, Sample, Source, TrackReader, BOX_HEADER};

// `tfhd` flags.
const BASE_DATA_OFFSET: u32 = 0x1;
const SAMPLE_DESCRIPTION_INDEX: u32 = 0x2;
const DEFAULT_DURATION: u32 = 0x8;
const DEFAULT_SIZE: u32 = 0x10;
const DEFAULT_FLAGS: u32 = 0x20;
const DEFAULT_BASE_IS_MOOF: u32 = 0x2_0000;

// `trun` flags.
const DATA_OFFSET: u32 = 0x1;
const FIRST_SAMPLE_FLAGS: u32 = 0x4;
const SAMPLE_DURATION: u32 = 0x100;
const SAMPLE_SIZE: u32 = 0x200;
const SAMPLE_FLAGS: u32 = 0x400;
const SAMPLE_COMPOSITION_OFFSET: u32 = 0x800;

/// The bit in a sample's flags that says it is not a sync sample.
const NON_SYNC_SAMPLE: u32 = 0x1_0000;

/// Values for the samples whose `trun` doesn't state them.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Defaults {
    duration: Option<u32>,
    size: Option<u32>,
    flags: Option<u32>,
}

impl Defaults {
    /// Each value from `self` when it is stated there, else from `other`.
    fn or(self, other: Defaults) -> Defaults {
        Defaults {
            duration: self.duration.or(other.duration),
            size: self.size.or(other.size),
            flags: self.flags.or(other.flags),
        }
    }
}

/// Why a fragment can't be read, or not all of it.
struct Damage {
    /// Where the fragment's `moof` starts in the file.
    at: u64,
    reason: String,
}

/// How much of a `moof` is looked at if its size is wrong or the file ends in
/// it. A whole one of a megabyte would be large already.
const MOST_OF_A_CUT_MOOF: u64 = 1 << 26;

/// Every track's defaults from `mvex`, by track ID. `None` without that box:
/// then the file says nothing about fragments, which some have all the same.
pub(super) fn read_mvex(
    data: &[u8],
    (moov_body, moov_end): (usize, usize),
) -> Result<Option<Vec<(u32, Defaults)>>, Error> {
    find_box(data, moov_body, moov_end, b"mvex")
        .map(|(_, body, end)| read_trex(data, body, end))
        .transpose()
}

/// Read every `moof` after `moov`, which ends at `moov_end`, and add its
/// samples to `readers`.
///
/// `skipped` are the tracks this demuxer can't carry; their data still
/// counts, because a later `traf` may start where theirs ends. Returns what
/// was wrong with the end of the file, if anything was.
pub(super) fn read(
    source: &Source,
    moov_end: u64,
    trex: Option<Vec<(u32, Defaults)>>,
    readers: &mut [TrackReader],
    skipped: &[SkippedTrack],
) -> Result<Option<String>, Error> {
    let mut is_fragmented = trex.is_some();
    let trex = trex.unwrap_or_default();
    let mut damage: Option<Damage> = None;
    let mut headers = Headers::new(source);
    let mut pos = moov_end;
    while pos < source.len() {
        let head = headers.at(pos, BOX_HEADER)?;
        let mut looked_at = u64::MAX;
        let (fourcc, body, end) = match box_header(head, pos, source.len()) {
            Ok(found) => found,
            Err(_) if head.get(4..8) == Some(b"moof") => {
                // The file ends inside this `moof`. Whatever is whole in it
                // still counts, for data that came before it.
                looked_at = MOST_OF_A_CUT_MOOF;
                (*b"moof", pos + 8, source.len())
            }
            Err(_) if is_fragmented => {
                // Most often an `mdat` that was cut off. If there is another
                // fragment further on, this box's size is wrong instead.
                match find_next_moof(source, pos + 4)? {
                    Some(next) => {
                        damage.get_or_insert_with(|| Damage {
                            at: pos,
                            reason: "a box with an impossible size".into(),
                        });
                        pos = next;
                        continue;
                    }
                    None => break,
                }
            }
            // Something other than boxes after a plain file.
            Err(_) => break,
        };
        if &fourcc == b"moof" {
            is_fragmented = true;
            let marks: Vec<_> = readers.iter().map(TrackMark::of).collect();
            let data = source.read_up_to(pos, looked_at.min(end - pos))?;
            let mut moof = Moof {
                data: &data,
                start: pos,
                file_length: source.len(),
                trex: &trex,
                readers,
                skipped,
                previous_end: None,
                damage: None,
            };
            moof.read((body - pos) as usize, data.len())?;
            let found = moof.damage;
            let added = readers
                .iter()
                .zip(&marks)
                .any(|(reader, mark)| reader.samples.len() > mark.samples);
            if let Some(first) = &damage {
                if added && found.is_none() {
                    return Err(Error::Demux(format!(
                        "the fragment at 0x{:x} is damaged ({}), and there are more after it",
                        first.at, first.reason
                    )));
                }
                // Reading stopped at the first damaged fragment.
                for (reader, mark) in readers.iter_mut().zip(&marks) {
                    mark.restore(reader);
                }
            } else {
                damage = found.map(|reason| Damage { at: pos, reason });
            }
        }
        pos = end;
    }
    Ok(damage.map(|damage| {
        format!(
            "the fragment at 0x{:x} is damaged: {}",
            damage.at, damage.reason
        )
    }))
}

/// The next place at or after `pos` that looks like the start of a `moof`:
/// its name, then an `mfhd` of the right size as its first child.
fn find_next_moof(source: &Source, mut pos: u64) -> Result<Option<u64>, Error> {
    const LENGTH: usize = 16;
    const PIECE: u64 = 1 << 20;
    loop {
        let piece = source.read_up_to(pos, PIECE)?;
        let found = piece.windows(LENGTH).position(|window| {
            &window[4..8] == b"moof"
                && window[8..12] == 16u32.to_be_bytes()
                && &window[12..16] == b"mfhd"
        });
        if let Some(found) = found {
            return Ok(Some(pos + found as u64));
        }
        if (piece.len() as u64) < PIECE {
            return Ok(None);
        }
        // One may start here and end in the next piece.
        pos += PIECE - (LENGTH as u64 - 1);
    }
}

fn read_trex(data: &[u8], body: usize, end: usize) -> Result<Vec<(u32, Defaults)>, Error> {
    all_boxes(data, body, end, b"trex")
        .into_iter()
        .map(|(_, body, end)| {
            if end - body < 24 {
                return Err(Error::Demux("truncated trex box".into()));
            }
            let defaults = Defaults {
                duration: Some(u32_at(data, body + 12)?),
                size: Some(u32_at(data, body + 16)?),
                flags: Some(u32_at(data, body + 20)?),
            };
            Ok((u32_at(data, body + 4)?, defaults))
        })
        .collect()
}

/// How far a track had been read, to go back to.
struct TrackMark {
    samples: usize,
    total_size: u64,
    next_decode: u64,
}

impl TrackMark {
    fn of(reader: &TrackReader) -> TrackMark {
        TrackMark {
            samples: reader.samples.len(),
            total_size: reader.total_size,
            next_decode: reader.next_decode,
        }
    }

    fn restore(&self, reader: &mut TrackReader) {
        reader.samples.truncate(self.samples);
        reader.total_size = self.total_size;
        reader.next_decode = self.next_decode;
    }
}

/// One `moof` box being read.
struct Moof<'a> {
    /// The box, from its header on.
    data: &'a [u8],
    /// Where it starts in the file.
    start: u64,
    file_length: u64,
    trex: &'a [(u32, Defaults)],
    readers: &'a mut [TrackReader],
    skipped: &'a [SkippedTrack],
    /// Where the data of the `traf` before this one ends.
    previous_end: Option<u64>,
    /// The first thing found wrong.
    damage: Option<String>,
}

/// What `tfhd` and `tfdt` say about a `traf`'s samples.
struct Header {
    track_id: u32,
    base: Option<u64>,
    defaults: Defaults,
}

/// Which track a `traf` belongs to.
enum Target {
    /// Its place in `readers`.
    Reader(usize),
    Skipped,
}

impl Moof<'_> {
    fn damaged(&mut self, reason: impl Into<String>) {
        self.damage.get_or_insert_with(|| reason.into());
    }

    fn read(&mut self, body: usize, end: usize) -> Result<(), Error> {
        let mut is_first = true;
        let mut pos = body;
        while pos < end {
            let (fourcc, body, box_end) = match read_box(self.data, pos, end) {
                Ok(found) => found,
                Err(e) => {
                    self.damaged(e.to_string());
                    // A file cut off inside this `traf` may still hold whole
                    // `trun` boxes for data that came earlier.
                    if self.data.get(pos + 4..pos + 8) != Some(b"traf") {
                        return Ok(());
                    }
                    (*b"traf", pos + 8, end)
                }
            };
            if &fourcc == b"traf" {
                self.read_traf(body, box_end, is_first)?;
                is_first = false;
            }
            pos = box_end;
        }
        Ok(())
    }

    /// Read one `traf`. Anything wrong with it is noted as damage; the
    /// `trun` boxes before that still count.
    fn read_traf(&mut self, body: usize, end: usize, is_first: bool) -> Result<(), Error> {
        let data = self.data;
        let Some((_, tfhd_body, tfhd_end)) = find_box(data, body, end, b"tfhd") else {
            self.previous_end = None;
            self.damaged("a traf without a tfhd");
            return Ok(());
        };
        let Some(header) = read_tfhd(data, tfhd_body, tfhd_end, self.start) else {
            self.previous_end = None;
            self.damaged("a tfhd that is too short");
            return Ok(());
        };
        let track_id = header.track_id;
        let target = match self
            .readers
            .iter()
            .position(|reader| reader.track.id.0 == track_id)
        {
            Some(index) => Target::Reader(index),
            None => {
                if !self.skipped.iter().any(|track| track.id == track_id) {
                    self.damaged(format!("it has samples for track {track_id}, which moov doesn't have"));
                }
                Target::Skipped
            }
        };
        let trex = self
            .trex
            .iter()
            .find(|(id, _)| *id == track_id)
            .map(|(_, defaults)| *defaults);
        let defaults = header.defaults.or(trex.unwrap_or_default());

        // Without a base, the first `traf` counts from the `moof` and a later
        // one from the end of the data before it.
        let base = match header.base {
            Some(base) => Some(base),
            None if is_first => Some(self.start),
            None => self.previous_end,
        };

        if let Target::Reader(index) = target {
            // Without a `tfdt`, decode time goes on from the last sample.
            if let Some((_, tfdt_body, tfdt_end)) = find_box(data, body, end, b"tfdt") {
                let Some(time) = read_tfdt(data, tfdt_body, tfdt_end) else {
                    self.previous_end = None;
                    self.damaged("a tfdt that is too short or of an unknown version");
                    return Ok(());
                };
                self.readers[index].next_decode = time;
            }
        }

        let mut data_pos = base;
        let mut pos = body;
        while pos < end {
            let (fourcc, trun_body, trun_end) = match read_box(data, pos, end) {
                Ok(found) => found,
                Err(e) => {
                    self.previous_end = None;
                    self.damaged(e.to_string());
                    return Ok(());
                }
            };
            pos = trun_end;
            if &fourcc != b"trun" {
                continue;
            }
            let Some(run) = Run::read(data, trun_body, trun_end) else {
                self.previous_end = None;
                self.damaged("a trun that is too short for the samples it lists");
                return Ok(());
            };
            let is_read = matches!(target, Target::Reader(_));
            if is_read && trex.is_none() && run.needs(&defaults) {
                return Err(Error::Demux(format!(
                    "track {track_id} has no trex box, and the fragment at 0x{:x} relies on its defaults",
                    self.start
                )));
            }
            let start = match run.data_offset {
                Some(offset) => base.and_then(|base| base.checked_add_signed(i64::from(offset))),
                None => data_pos,
            };
            let Some(start) = start else {
                self.previous_end = None;
                self.damaged("a trun whose data has no known place");
                return Ok(());
            };
            data_pos = run.data_end(data, start, &defaults);
            if let Target::Reader(index) = target {
                let reader = &mut self.readers[index];
                let added = run.add_samples(data, start, self.file_length, &defaults, reader);
                if let Err(reason) = added {
                    self.damaged(reason);
                    // Later samples of this track would leave a gap. The end
                    // of its data still counts for the next `traf`.
                    return self.skip_runs(pos, end, base, data_pos, &defaults);
                }
            }
        }
        self.previous_end = data_pos;
        Ok(())
    }

    /// Go over the `trun` boxes from `pos` on, only to find where the
    /// `traf`'s data ends.
    fn skip_runs(
        &mut self,
        mut pos: usize,
        end: usize,
        base: Option<u64>,
        mut data_pos: Option<u64>,
        defaults: &Defaults,
    ) -> Result<(), Error> {
        while let Ok((fourcc, body, box_end)) = read_box(self.data, pos, end) {
            pos = box_end;
            if &fourcc != b"trun" {
                continue;
            }
            data_pos = Run::read(self.data, body, box_end).and_then(|run| {
                let start = match run.data_offset {
                    Some(offset) => base?.checked_add_signed(i64::from(offset))?,
                    None => data_pos?,
                };
                run.data_end(self.data, start, defaults)
            });
        }
        self.previous_end = data_pos;
        Ok(())
    }
}

/// `None` when the box is too short for the fields its flags announce.
fn read_tfhd(data: &[u8], body: usize, end: usize, moof_start: u64) -> Option<Header> {
    let mut fields = Fields { data, pos: body, end };
    let flags = fields.u32()? & 0x00ff_ffff;
    let track_id = fields.u32()?;
    let base = if flags & BASE_DATA_OFFSET != 0 {
        Some(fields.u64()?)
    } else if flags & DEFAULT_BASE_IS_MOOF != 0 {
        Some(moof_start)
    } else {
        None
    };
    if flags & SAMPLE_DESCRIPTION_INDEX != 0 {
        fields.u32()?;
    }
    let mut optional = |flag: u32| {
        if flags & flag != 0 {
            fields.u32().map(Some)
        } else {
            Some(None)
        }
    };
    Some(Header {
        track_id,
        base,
        defaults: Defaults {
            duration: optional(DEFAULT_DURATION)?,
            size: optional(DEFAULT_SIZE)?,
            flags: optional(DEFAULT_FLAGS)?,
        },
    })
}

/// The decode time of a `traf`'s first sample.
fn read_tfdt(data: &[u8], body: usize, end: usize) -> Option<u64> {
    let mut fields = Fields { data, pos: body, end };
    match fields.u32()? >> 24 {
        0 => fields.u32().map(u64::from),
        1 => fields.u64(),
        _ => None,
    }
}

/// Reads fields one after another, up to the end of their box.
struct Fields<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl Fields<'_> {
    fn u32(&mut self) -> Option<u32> {
        let next = self.pos.checked_add(4).filter(|&next| next <= self.end)?;
        let value = u32_at(self.data, self.pos).ok()?;
        self.pos = next;
        Some(value)
    }

    fn i32(&mut self) -> Option<i32> {
        self.u32().map(|value| value as i32)
    }

    fn u64(&mut self) -> Option<u64> {
        let next = self.pos.checked_add(8).filter(|&next| next <= self.end)?;
        let value = u64_at(self.data, self.pos).ok()?;
        self.pos = next;
        Some(value)
    }
}

/// One `trun` box: samples that lie back to back in the file.
struct Run {
    flags: u32,
    count: u32,
    data_offset: Option<i32>,
    first_sample_flags: Option<u32>,
    /// Where the list of samples starts, and how long one entry is.
    entries: usize,
    entry_size: usize,
}

/// What one entry of a `trun` states, or else its default.
struct Entry {
    duration: u32,
    size: u32,
    flags: u32,
    composition: i32,
}

impl Run {
    /// `None` when the box is too short for the samples it claims.
    fn read(data: &[u8], body: usize, end: usize) -> Option<Run> {
        let mut fields = Fields { data, pos: body, end };
        let flags = fields.u32()? & 0x00ff_ffff;
        let count = fields.u32()?;
        let data_offset = if flags & DATA_OFFSET != 0 {
            Some(fields.i32()?)
        } else {
            None
        };
        let first_sample_flags = if flags & FIRST_SAMPLE_FLAGS != 0 {
            Some(fields.u32()?)
        } else {
            None
        };
        let stated = flags
            & (SAMPLE_DURATION | SAMPLE_SIZE | SAMPLE_FLAGS | SAMPLE_COMPOSITION_OFFSET);
        let entry_size = 4 * stated.count_ones() as usize;
        let entries = fields.pos;
        let listed = (count as usize).checked_mul(entry_size)?;
        if listed > end - entries {
            return None;
        }
        Some(Run {
            flags,
            count,
            data_offset,
            first_sample_flags,
            entries,
            entry_size,
        })
    }

    /// Whether some sample needs a value that neither this box nor
    /// `defaults` states.
    fn needs(&self, defaults: &Defaults) -> bool {
        let missing = |flag: u32, default: Option<u32>| self.flags & flag == 0 && default.is_none();
        let flags_cover = self.first_sample_flags.is_some() && self.count <= 1;
        self.count > 0
            && (missing(SAMPLE_DURATION, defaults.duration)
                || missing(SAMPLE_SIZE, defaults.size)
                || (missing(SAMPLE_FLAGS, defaults.flags) && !flags_cover))
    }

    fn entry(&self, data: &[u8], index: u32, defaults: &Defaults) -> Entry {
        let start = self.entries + index as usize * self.entry_size;
        let mut fields = Fields {
            data,
            pos: start,
            end: start + self.entry_size,
        };
        // `read` checked that every entry is there, so none of these fail.
        let mut field = |flag: u32, default: Option<u32>| {
            let stated = if self.flags & flag != 0 { fields.u32() } else { None };
            stated.or(default).unwrap_or(0)
        };
        let duration = field(SAMPLE_DURATION, defaults.duration);
        let size = field(SAMPLE_SIZE, defaults.size);
        let first_flags = self.first_sample_flags.filter(|_| index == 0);
        let flags = field(SAMPLE_FLAGS, defaults.flags);
        // Version 0 counts offsets as unsigned and version 1 as signed, but
        // some writers store negative ones in version 0, as in `ctts`.
        let composition = field(SAMPLE_COMPOSITION_OFFSET, None) as i32;
        Entry {
            duration,
            size,
            flags: first_flags.unwrap_or(flags),
            composition,
        }
    }

    /// Where this run's data ends when it starts at `start`. `None` when the
    /// samples' sizes aren't known.
    fn data_end(&self, data: &[u8], start: u64, defaults: &Defaults) -> Option<u64> {
        let length = if self.count == 0 {
            0
        } else if self.flags & SAMPLE_SIZE == 0 {
            u64::from(defaults.size?) * u64::from(self.count)
        } else {
            // At most 2^32 sizes of 32 bits each: the sum fits.
            (0..self.count)
                .map(|i| u64::from(self.entry(data, i, defaults).size))
                .sum()
        };
        start.checked_add(length)
    }

    /// Add this run's samples to `reader`, up to the first whose bytes aren't
    /// all in the file. The error says why the rest is missing.
    fn add_samples(
        &self,
        data: &[u8],
        start: u64,
        file_length: u64,
        defaults: &Defaults,
        reader: &mut TrackReader,
    ) -> Result<(), String> {
        // An entry can take no room in the box, so the count alone could ask
        // for any amount of memory. No file holds more samples than bytes.
        let room = file_length.saturating_sub(reader.samples.len() as u64);
        if u64::from(self.count) > room {
            return Err(format!("a trun that claims {} samples", self.count));
        }
        let mut pos = start;
        for i in 0..self.count {
            let entry = self.entry(data, i, defaults);
            // An absolute base can be close to 2^64.
            let end = pos
                .checked_add(u64::from(entry.size))
                .filter(|&end| end <= file_length)
                .ok_or("its data runs past the end of the file")?;
            // Samples may share bytes, but a copy or a decode handles each
            // one separately. `moov`'s tables have the same limit.
            let total_size = reader.total_size + u64::from(entry.size);
            if total_size > file_length {
                return Err("its sample sizes add up to more than the file".into());
            }
            let next_decode = reader
                .next_decode
                .checked_add(u64::from(entry.duration))
                .filter(|&next| fits_in_nanoseconds(next, reader.timescale))
                .ok_or("a decode time that is too large")?;
            reader.samples.push(Sample {
                offset: pos as usize,
                size: entry.size,
                decode: reader.next_decode,
                composition: i64::from(entry.composition),
                keyframe: entry.flags & NON_SYNC_SAMPLE == 0,
            });
            reader.total_size = total_size;
            reader.next_decode = next_decode;
            pos = end;
        }
        Ok(())
    }
}

/// Whether a time in track ticks, and what an edit list may add to it, fits
/// in the 64 bits of nanoseconds that a packet's time has.
fn fits_in_nanoseconds(ticks: u64, timescale: u64) -> bool {
    u128::from(ticks) * 1_000_000_000 / u128::from(timescale) <= u128::from(u64::MAX / 2)
}
