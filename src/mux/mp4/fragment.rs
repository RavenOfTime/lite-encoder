//! Fragmented MP4: a file that can be played while it is being written.
//!
//! `ftyp` and a `moov` with empty tables come first, then a `moof` and an
//! `mdat` for every fragment. Nothing written is ever changed, so `out` can
//! be a pipe, and a recording that is cut off plays up to its last whole
//! fragment.

use std::io::Write;
use std::time::Duration;

use bytes::Bytes;

use crate::codec::h265::hvcc;
use crate::media::tags::ilst;
use crate::media::{Metadata, Packet, Track};
use crate::Error;

use super::about::{creation_time, Naming};
use super::boxes::{self, bx, Edit, SampleSummary, TrakHeader, MOVIE_TIMESCALE};
use super::track::{Setup, TrackWriter};
use super::{opus, vp9};

/// A fragment is ended early rather than let it grow past this many bytes:
/// `trun` counts its data offset in 31 bits.
const MAX_FRAGMENT_BYTES: usize = 1 << 30;

// `tfhd` flags.
const DEFAULT_DURATION: u32 = 0x8;
const DEFAULT_FLAGS: u32 = 0x20;
const DEFAULT_BASE_IS_MOOF: u32 = 0x2_0000;

// `trun` flags.
const DATA_OFFSET: u32 = 0x1;
const FIRST_SAMPLE_FLAGS: u32 = 0x4;
const SAMPLE_DURATION: u32 = 0x100;
const SAMPLE_SIZE: u32 = 0x200;
const SAMPLE_FLAGS: u32 = 0x400;
const SAMPLE_COMPOSITION_OFFSET: u32 = 0x800;

/// Sample flags for a key frame: it depends on no other sample.
const KEY_SAMPLE: u32 = 0x0200_0000;
/// And for any other: it does, and it is not a sync sample.
const OTHER_SAMPLE: u32 = 0x0101_0000;

/// Where [`FragmentedMp4Muxer`] ends its fragments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentOptions {
    /// A fragment ends before a video key frame once it is at least this
    /// long. 0 starts one at every key frame.
    pub min_duration: Duration,
    /// A fragment that got this long ends without a key frame: in a file with
    /// only sound, or where key frames are far apart.
    pub max_duration: Duration,
    /// What kind of file it says that it is, as in [`Mp4Muxer::set_brand`](super::Mp4Muxer::set_brand).
    pub brand: Option<[u8; 4]>,
}

impl Default for FragmentOptions {
    fn default() -> Self {
        FragmentOptions {
            min_duration: Duration::ZERO,
            max_duration: Duration::from_secs(5),
            brand: None,
        }
    }
}

/// A packet waiting for its fragment to be written.
struct Pending {
    data: Bytes,
    /// Presentation time in the track's timescale.
    pts: u64,
    /// How long a sound packet lasts; 0 for a picture.
    length: u32,
    keyframe: bool,
}

struct FragmentTrack {
    writer: TrackWriter,
    pending: Vec<Pending>,
    /// The smallest packet time so far, and the largest in `pending`.
    earliest: Option<Duration>,
    latest: Duration,
    /// The packet time, in ticks, that is time 0 in the track: when the file
    /// starts to be seen or heard. An Opus track starts its pre-skip earlier,
    /// so there this can be negative.
    zero: i64,
    /// How far presentation times are moved up in the track, so that no
    /// picture is shown before it is decoded. The edit list takes it off.
    shift: u64,
    /// Where the last fragment's decode time starts and ends.
    last_decode: u64,
    next_decode: u64,
    /// The last sample's duration in the last fragment.
    last_duration: u32,
    /// The roll distance that `moov` states for an Opus track.
    roll: u16,
    /// Whether `moov` says that an H.265 track's samples may hold parameter
    /// sets (`hev1`).
    is_hev1: bool,
    /// Points to start playing at, for `mfra`.
    entries: Vec<RandomAccess>,
}

/// Where a key frame is.
struct RandomAccess {
    /// When it is shown, in the track's ticks.
    time: u64,
    moof_offset: u64,
    traf_number: u32,
    sample_number: u32,
}

/// Decode and composition timing for one track's part of a fragment.
struct RunTiming {
    first_decode: u64,
    durations: Vec<u32>,
    offsets: Vec<i32>,
}

/// Writes a fragmented MP4 file, to any [`Write`]. See
/// [`FragmentOptions`] for where fragments end.
pub struct FragmentedMp4Muxer<W: Write> {
    out: W,
    options: FragmentOptions,
    tracks: Vec<FragmentTrack>,
    about: Metadata,
    /// The video track whose key frames start fragments.
    leader: Option<usize>,
    /// The earliest packet time in the open fragment.
    fragment_start: Option<Duration>,
    pending_bytes: usize,
    /// The time 0 that it has in common with other files; see
    /// [`Self::share_start`].
    shared_start: Option<Duration>,
    /// The next packet starts a fragment.
    is_over: bool,
    /// Whether `ftyp` and `moov` are written.
    has_header: bool,
    /// How many bytes and how many fragments are written.
    position: u64,
    fragments: u32,
}

impl<W: Write> FragmentedMp4Muxer<W> {
    /// Nothing is written until the first fragment is: `moov` states things
    /// that only the first packets show.
    pub fn new(out: W, tracks: Vec<Track>, options: FragmentOptions) -> Result<Self, Error> {
        if tracks.is_empty() {
            return Err(Error::Mux("an MP4 file needs at least one track".into()));
        }
        if let Some(track) = tracks.iter().find(|track| track.codec.sample_bytes().is_some()) {
            return Err(Error::Mux(format!(
                "a fragmented MP4 file cannot have {} sound here",
                track.codec.name()
            )));
        }
        let tracks = tracks
            .into_iter()
            .map(|track| {
                Ok(FragmentTrack {
                    writer: TrackWriter::new(track)?,
                    pending: Vec::new(),
                    earliest: None,
                    latest: Duration::ZERO,
                    zero: 0,
                    shift: 0,
                    last_decode: 0,
                    next_decode: 0,
                    last_duration: 0,
                    roll: 0,
                    is_hev1: false,
                    entries: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let leader = tracks.iter().position(|t| !t.writer.is_audio());
        Ok(FragmentedMp4Muxer {
            out,
            options,
            tracks,
            leader,
            fragment_start: None,
            pending_bytes: 0,
            shared_start: None,
            is_over: false,
            has_header: false,
            about: Metadata::default(),
            position: 0,
            fragments: 0,
        })
    }

    /// What the file is to say about itself. Nothing happens once a fragment is
    /// written.
    pub fn set_metadata(&mut self, metadata: Metadata) {
        self.about = metadata;
    }

    /// Count times from `start`, the packet time at which the first of several
    /// files is seen or heard. This comes before the first fragment is written.
    pub(crate) fn share_start(&mut self, start: Duration) {
        self.shared_start = Some(start);
    }

    /// End the open fragment before the next packet, whatever the options say.
    pub(crate) fn end_before_next(&mut self) {
        self.is_over = true;
    }

    /// When the last fragment of the first track starts and ends, and how many
    /// ticks of that a second has.
    pub(crate) fn last_fragment(&self) -> (u64, u64, u32) {
        let track = &self.tracks[0];
        (track.last_decode, track.next_decode, track.writer.timescale)
    }

    /// How long the first track goes on before it is heard.
    pub(crate) fn pre_skip(&self) -> Duration {
        let writer = &self.tracks[0].writer;
        Duration::from_secs(u64::from(writer.pre_skip())) / writer.timescale
    }

    /// Add a packet, after writing the fragment before it if it starts a new
    /// one.
    pub fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        let index = self
            .tracks
            .iter()
            .position(|t| t.writer.track.id == pkt.track)
            .ok_or_else(|| Error::Mux(format!("unknown track {:?}", pkt.track)))?;
        match self.tracks[index].writer.gather(pkt) {
            Some(whole) => self.write_sample(index, &whole),
            None => Ok(()),
        }
    }

    fn write_sample(&mut self, index: usize, pkt: &Packet) -> Result<(), Error> {
        if self.has_header && self.tracks[index].writer.is_unknown_ac3() {
            return Err(Error::Mux(
                "the first AC-3 packet came too late to describe its track".into(),
            ));
        }
        let had_vp9_key = self.tracks[index].writer.vp9_key.is_some();
        let prepared = self.tracks[index].writer.prepare(pkt)?;
        if self.has_header {
            self.tracks[index].check_against_header(prepared.pts, had_vp9_key, pkt)?;
        }
        if std::mem::take(&mut self.is_over) || self.starts_fragment(index, pkt, prepared.data.len()) {
            self.write_fragment(Some((index, prepared.pts)))?;
        }

        self.fragment_start = Some(match self.fragment_start {
            Some(start) => start.min(pkt.pts),
            None => pkt.pts,
        });
        self.pending_bytes += prepared.data.len();
        let track = &mut self.tracks[index];
        track.earliest = Some(track.earliest.map_or(pkt.pts, |time| time.min(pkt.pts)));
        track.latest = track.latest.max(pkt.pts);
        track.pending.push(Pending {
            data: prepared.data,
            pts: prepared.pts,
            length: prepared.length,
            keyframe: pkt.keyframe,
        });
        Ok(())
    }

    /// Whether the open fragment ends before this packet.
    fn starts_fragment(&self, index: usize, pkt: &Packet, size: usize) -> bool {
        let Some(start) = self.fragment_start else {
            return false;
        };
        if size > MAX_FRAGMENT_BYTES.saturating_sub(self.pending_bytes) {
            return true;
        }
        let length = pkt.pts.saturating_sub(start);
        let is_overdue = length >= self.options.max_duration;
        let Some(leader) = self.leader else {
            return is_overdue;
        };
        let video = &self.tracks[leader];
        if index == leader {
            if video.pending.is_empty() {
                // Only sound so far. It can share its fragment with the first
                // picture, unless it has gone on for too long.
                return is_overdue;
            }
            if pkt.keyframe && length >= self.options.min_duration {
                return true;
            }
            // Without a key frame, a picture that is shown after all of those
            // before it is the best place: none of the pictures after it are
            // shown before one of those. There always is one soon, but a
            // damaged stream may not have any.
            let goes_on = pkt.pts > video.latest;
            is_overdue && (goes_on || length >= self.options.max_duration.saturating_mul(2))
        } else {
            // The next picture ends the fragment, if there is one soon.
            let is_behind = |by: Duration| video.latest.saturating_add(by) < pkt.pts;
            is_overdue && (video.pending.is_empty() || is_behind(Duration::from_secs(1)))
        }
    }

    /// End the open fragment and write it, so that everything so far can be
    /// played.
    pub fn flush(&mut self) -> Result<(), Error> {
        self.write_open_samples()?;
        self.write_fragment(None)?;
        self.out.flush()?;
        Ok(())
    }

    /// Take the packets that wait for others to make a sample with as they
    /// are.
    fn write_open_samples(&mut self) -> Result<(), Error> {
        for index in 0..self.tracks.len() {
            if let Some(rest) = self.tracks[index].writer.take_open() {
                self.write_sample(index, &rest)?;
            }
        }
        Ok(())
    }

    /// Write the last fragment and the `mfra` box, which lists where the key
    /// frames are, and report the total byte count.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.write_open_samples()?;
        self.write_fragment(None)?;
        // Only when there never was a packet.
        if !self.has_header {
            self.write_header()?;
        }
        let mfra = self.mfra();
        self.write(&mfra)?;
        self.out.flush()?;
        Ok(self.position)
    }

    fn write(&mut self, data: &[u8]) -> Result<(), Error> {
        self.out.write_all(data)?;
        self.position += data.len() as u64;
        Ok(())
    }

    fn write_header(&mut self) -> Result<(), Error> {
        // The file starts when its first packet is seen, or heard once the
        // samples that only warm up the decoder are over.
        let audible = |t: &FragmentTrack| {
            let pre_skip = Duration::from_secs(u64::from(t.writer.pre_skip()));
            t.earliest?.checked_add(pre_skip / t.writer.timescale)
        };
        let first = self.tracks.iter().filter_map(audible).min().unwrap_or_default();
        let start = self.shared_start.unwrap_or(first);
        for t in &mut self.tracks {
            // Pictures' times are cut to whole ticks and sound's are rounded,
            // and this time has to go the same way.
            let round = if t.writer.is_audio() { 500_000_000 } else { 0 };
            let ticks = start
                .as_nanos()
                .checked_mul(u128::from(t.writer.timescale))
                .ok_or_else(|| Error::Mux("timestamp overflows".into()))?
                .saturating_add(round)
                / 1_000_000_000;
            t.zero = i64::try_from(ticks)
                .map_err(|_| Error::Mux("timestamp overflows".into()))?
                - i64::from(t.writer.pre_skip());
            t.shift = reorder_delay(&t.pending);
            t.roll = t.roll_distance();
            if let Setup::H265 { .. } = t.writer.setup {
                // Later packets may bring parameter sets too, unless the
                // record says that it has all of them.
                let is_complete = hvcc::is_complete(&t.writer.track.extra_data)?;
                t.is_hev1 = t.writer.has_in_band_sets || !is_complete;
                t.writer.has_in_band_sets = t.is_hev1;
            }
        }

        let are_sound = self.tracks.iter().map(|t| t.writer.is_audio());
        let namings = Naming::of_all(&self.about, are_sound, None);
        let mut traks = Vec::new();
        let mut mvex = Vec::new();
        for (i, t) in self.tracks.iter().enumerate() {
            let id = (i + 1) as u32;
            let mut edits = Vec::new();
            let hidden = t.shift.saturating_add(u64::from(t.writer.pre_skip()));
            if hidden > 0 || matches!(t.writer.setup, Setup::Opus(_)) {
                edits.push(Edit {
                    duration: 0, // to the end
                    media_time: i64::try_from(hidden)
                        .map_err(|_| Error::Mux("edit list media_time overflows".into()))?,
                });
            }
            let header = TrakHeader {
                id,
                movie_duration: 0,
                media_duration: 0,
                edits,
            };
            let entry = boxes::sample_entry(&t.writer, &t.summary(), false)?;
            traks.extend_from_slice(&boxes::trak_box(
                &t.writer,
                &header,
                &namings[i],
                &entry,
                &t.empty_tables(),
            ));

            let mut trex = vec![0u8; 4]; // version+flags
            trex.extend_from_slice(&id.to_be_bytes());
            trex.extend_from_slice(&1u32.to_be_bytes()); // default_sample_description_index
            // Default duration, size and flags; each `traf` has its own.
            trex.extend_from_slice(&[0u8; 12]);
            mvex.extend_from_slice(&bx(b"trex", &trex));
        }
        let mut moov = boxes::mvhd_box(0, creation_time(&self.about), self.tracks.len() as u32 + 1);
        moov.extend_from_slice(&traks);
        moov.extend_from_slice(&bx(b"mvex", &mvex));
        moov.extend_from_slice(&ilst::write(&self.about.clone().counted_from(start)));

        let ftyp = boxes::ftyp_box(self.tracks.iter().map(|t| &t.writer), true, false, self.options.brand);
        self.write(&ftyp)?;
        self.write(&bx(b"moov", &moov))?;
        self.has_header = true;
        Ok(())
    }

    /// Write every waiting packet as one fragment, if there are any. `next`
    /// is the packet that comes after it: its track and time.
    fn write_fragment(&mut self, next: Option<(usize, u64)>) -> Result<(), Error> {
        if self.fragment_start.is_none() {
            return Ok(());
        }
        if !self.has_header {
            self.write_header()?;
        }
        let mut timings = Vec::with_capacity(self.tracks.len());
        for (i, t) in self.tracks.iter().enumerate() {
            let next = next.filter(|&(index, _)| index == i).map(|(_, pts)| pts);
            timings.push(t.timing(next)?);
        }

        self.fragments = self.fragments.checked_add(1).ok_or_else(|| {
            Error::Mux("an MP4 file holds at most 4294967295 fragments".into())
        })?;
        // The offsets of the data depend on the size of the `moof`, which
        // doesn't depend on the offsets.
        let size = self.moof(&timings, 0)?.len();
        let moof = self.moof(&timings, size + 8)?;
        let moof_offset = self.position;
        let mdat_size = u32::try_from(self.pending_bytes + 8)
            .map_err(|_| Error::Mux("a fragment holds at most 4 GB".into()))?;
        self.write(&moof)?;
        self.write(&mdat_size.to_be_bytes())?;
        self.write(b"mdat")?;
        let mut traf_number = 0;
        for (i, timing) in timings.iter().enumerate() {
            let pending = std::mem::take(&mut self.tracks[i].pending);
            if pending.is_empty() {
                continue;
            }
            traf_number += 1;
            self.tracks[i].wrote_run(&pending, timing, moof_offset, traf_number);
            for packet in &pending {
                self.write(&packet.data)?;
            }
        }
        self.pending_bytes = 0;
        self.fragment_start = None;
        Ok(())
    }

    /// The `moof` box for every waiting packet, when their bytes start
    /// `data_start` bytes after the `moof` does.
    fn moof(&self, timings: &[RunTiming], data_start: usize) -> Result<Vec<u8>, Error> {
        let mut mfhd = vec![0u8; 4]; // version+flags
        mfhd.extend_from_slice(&self.fragments.to_be_bytes()); // sequence_number
        let mut moof = bx(b"mfhd", &mfhd);
        let mut offset = data_start;
        for (i, (t, timing)) in self.tracks.iter().zip(timings).enumerate() {
            if t.pending.is_empty() {
                continue;
            }
            let data_offset = i32::try_from(offset)
                .map_err(|_| Error::Mux("a fragment holds at most 2 GB".into()))?;
            moof.extend_from_slice(&t.traf((i + 1) as u32, timing, data_offset));
            offset += t.pending.iter().map(|p| p.data.len()).sum::<usize>();
        }
        Ok(bx(b"moof", &moof))
    }

    /// Where the key frames of every track are, for a player that seeks.
    fn mfra(&self) -> Vec<u8> {
        let mut mfra = Vec::new();
        for (i, t) in self.tracks.iter().enumerate() {
            let mut tfra = vec![1, 0, 0, 0]; // version 1: 64-bit times and offsets
            tfra.extend_from_slice(&((i + 1) as u32).to_be_bytes());
            tfra.extend_from_slice(&0x3fu32.to_be_bytes()); // the three numbers take 4 bytes
            tfra.extend_from_slice(&(t.entries.len() as u32).to_be_bytes());
            for entry in &t.entries {
                tfra.extend_from_slice(&entry.time.to_be_bytes());
                tfra.extend_from_slice(&entry.moof_offset.to_be_bytes());
                tfra.extend_from_slice(&entry.traf_number.to_be_bytes());
                tfra.extend_from_slice(&1u32.to_be_bytes()); // trun_number
                tfra.extend_from_slice(&entry.sample_number.to_be_bytes());
            }
            mfra.extend_from_slice(&bx(b"tfra", &tfra));
        }
        // `mfro` ends the file with the size of the whole `mfra`, so that a
        // player can find its start from there.
        let size = 8 + mfra.len() + 16;
        let mut mfro = vec![0u8; 4]; // version+flags
        mfro.extend_from_slice(&u32::try_from(size).unwrap_or(0).to_be_bytes());
        mfra.extend_from_slice(&bx(b"mfro", &mfro));
        bx(b"mfra", &mfra)
    }
}

/// How much later than its presentation time a picture is decoded at most,
/// when pictures are decoded at the sorted presentation times.
fn reorder_delay(pending: &[Pending]) -> u64 {
    let mut decode: Vec<u64> = pending.iter().map(|p| p.pts).collect();
    decode.sort_unstable();
    pending
        .iter()
        .zip(decode)
        .map(|(p, decode)| decode.saturating_sub(p.pts))
        .max()
        .unwrap_or(0)
}

/// The value that all of `values` have, if they do.
fn shared(values: impl IntoIterator<Item = u32>) -> Option<u32> {
    let mut values = values.into_iter();
    let first = values.next()?;
    values.all(|value| value == first).then_some(first)
}

impl FragmentTrack {
    /// Refuse a packet that `moov`, which can't be changed any more, is wrong
    /// for. `had_vp9_key` is whether an earlier packet was a VP9 key frame.
    fn check_against_header(
        &self,
        pts: u64,
        had_vp9_key: bool,
        pkt: &Packet,
    ) -> Result<(), Error> {
        if self.track_time(pts).is_none() {
            return Err(Error::Mux(format!(
                "the packet at {:?} is from before the start of the file, which is written already",
                pkt.pts
            )));
        }
        let assumed = vp9::KeyFrame::assumed(&self.writer.track.extra_data);
        if !had_vp9_key && self.writer.vp9_key.is_some_and(|key| key != assumed) {
            return Err(Error::Mux(
                "the first VP9 key frame came too late to describe its track".into(),
            ));
        }
        if self.writer.has_in_band_sets && !self.is_hev1 {
            return Err(Error::Mux(
                "an H.265 packet holds parameter sets, but the track's record said that none do"
                    .into(),
            ));
        }
        Ok(())
    }

    /// A packet time in ticks as a time in the track, or `None` when it is
    /// before the start.
    fn track_time(&self, pts: u64) -> Option<u64> {
        u64::try_from(i128::from(pts) - i128::from(self.zero)).ok()
    }

    fn summary(&self) -> SampleSummary {
        let times = self.pending.iter().map(|p| p.pts);
        let span = times.clone().max().zip(times.min());
        SampleSummary {
            // Nobody knows yet.
            bitrate: 0,
            // The last picture's length isn't known, so it doesn't count.
            count: (self.pending.len() as u64).saturating_sub(1),
            milliseconds: span.map_or(0, |(last, first)| {
                u64::try_from(
                    u128::from(last - first) * u128::from(MOVIE_TIMESCALE)
                        / u128::from(self.writer.timescale),
                )
                .unwrap_or(u64::MAX)
            }),
        }
    }

    /// How many Opus packets make up the pre-roll, going by the shortest one
    /// that waits.
    fn roll_distance(&self) -> u16 {
        let shortest = self.pending.iter().map(|p| p.length).min();
        opus::roll_packets(shortest.unwrap_or(opus::USUAL_PACKET))
    }

    /// Everything in `stbl` after `stsd`: tables without samples.
    fn empty_tables(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&bx(b"stts", &[0; 8]));
        b.extend_from_slice(&bx(b"stsc", &[0; 8]));
        b.extend_from_slice(&bx(b"stsz", &[0; 12]));
        b.extend_from_slice(&bx(b"stco", &[0; 8]));
        if matches!(self.writer.setup, Setup::Opus(_)) {
            for group_box in boxes::roll_group_boxes(self.roll, 0, 0) {
                b.extend_from_slice(&group_box);
            }
        }
        b
    }

    /// When the waiting packets are decoded. `next` is the time of the packet
    /// after them, when it is one of this track.
    ///
    /// Like in a plain file, decode times are the sorted presentation times.
    /// They never go back before the end of the last fragment.
    fn timing(&self, next: Option<u64>) -> Result<RunTiming, Error> {
        let shown = self
            .pending
            .iter()
            .map(|p| self.track_time(p.pts))
            .collect::<Option<Vec<u64>>>()
            .ok_or_else(|| Error::Mux("timestamp overflows".into()))?;
        let mut decode = shown.clone();
        decode.sort_unstable();
        let mut earliest = self.next_decode;
        for time in &mut decode {
            *time = earliest.max(*time);
            earliest = *time;
        }

        let mut durations = Vec::with_capacity(decode.len());
        for pair in decode.windows(2) {
            durations.push(
                u32::try_from(pair[1] - pair[0])
                    .map_err(|_| Error::Mux("sample duration overflows u32".into()))?,
            );
        }
        if let (Some(last), Some(&last_decode)) = (self.pending.last(), decode.last()) {
            durations.push(if self.writer.is_audio() {
                last.length
            } else {
                self.last_picture_duration(&durations, last_decode, next)
            });
        }

        let mut offsets = Vec::with_capacity(decode.len());
        for (&shown, &decode) in shown.iter().zip(&decode) {
            let offset = i128::from(shown) + i128::from(self.shift) - i128::from(decode);
            offsets.push(
                i32::try_from(offset)
                    .map_err(|_| Error::Mux("composition offset overflows".into()))?,
            );
        }
        Ok(RunTiming {
            first_decode: decode.first().copied().unwrap_or(self.next_decode),
            durations,
            offsets,
        })
    }

    /// How long the last picture of a fragment lasts.
    ///
    /// That is up to `next`, the first picture of the next fragment, when
    /// pictures are stored in the order they are shown. When they aren't,
    /// some that follow may be shown before `next`, so the shortest duration
    /// so far is used, which can't run into them.
    fn last_picture_duration(&self, durations: &[u32], last_decode: u64, next: Option<u64>) -> u32 {
        let usual = durations.iter().copied().min().unwrap_or(self.last_duration);
        let gap = next
            .and_then(|next| self.track_time(next)?.checked_sub(last_decode))
            .and_then(|gap| u32::try_from(gap).ok());
        match gap {
            Some(gap) if self.shift == 0 || usual == 0 => gap,
            Some(gap) => gap.min(usual),
            None => usual,
        }
    }

    /// The `traf` box for the waiting packets. Their bytes start `data_offset`
    /// bytes after the `moof` does.
    fn traf(&self, track_id: u32, timing: &RunTiming, data_offset: i32) -> Vec<u8> {
        let flags_of = |p: &Pending| if p.keyframe { KEY_SAMPLE } else { OTHER_SAMPLE };
        // What all samples share goes into `tfhd` once. The first sample's
        // flags have a place of their own, as it is often the only key frame.
        let duration = shared(timing.durations.iter().copied());
        let flags = shared(self.pending.iter().skip(1).map(flags_of));
        let first_flags = self.pending.first().map(flags_of);
        let (default_flags, first_flags) = match (flags, first_flags) {
            (Some(rest), Some(first)) if rest != first => (Some(rest), Some(first)),
            (Some(rest), _) => (Some(rest), None),
            (None, first) if self.pending.len() == 1 => (first, None),
            (None, _) => (None, None),
        };
        let has_offsets = timing.offsets.iter().any(|&offset| offset != 0);

        let mut tfhd_flags = DEFAULT_BASE_IS_MOOF;
        let mut tfhd = track_id.to_be_bytes().to_vec();
        for (flag, value) in [(DEFAULT_DURATION, duration), (DEFAULT_FLAGS, default_flags)] {
            if let Some(value) = value {
                tfhd_flags |= flag;
                tfhd.extend_from_slice(&value.to_be_bytes());
            }
        }
        let mut traf = full_box(b"tfhd", 0, tfhd_flags, &tfhd);
        traf.extend_from_slice(&full_box(b"tfdt", 1, 0, &timing.first_decode.to_be_bytes()));

        let mut trun_flags = DATA_OFFSET | SAMPLE_SIZE;
        let mut trun = (self.pending.len() as u32).to_be_bytes().to_vec();
        trun.extend_from_slice(&data_offset.to_be_bytes());
        if let Some(first) = first_flags {
            trun_flags |= FIRST_SAMPLE_FLAGS;
            trun.extend_from_slice(&first.to_be_bytes());
        }
        if duration.is_none() {
            trun_flags |= SAMPLE_DURATION;
        }
        if default_flags.is_none() {
            trun_flags |= SAMPLE_FLAGS;
        }
        if has_offsets {
            trun_flags |= SAMPLE_COMPOSITION_OFFSET;
        }
        for (i, packet) in self.pending.iter().enumerate() {
            if duration.is_none() {
                trun.extend_from_slice(&timing.durations[i].to_be_bytes());
            }
            // `TrackWriter::prepare` refuses packets over 4 GB.
            trun.extend_from_slice(&(packet.data.len() as u32).to_be_bytes());
            if default_flags.is_none() {
                trun.extend_from_slice(&flags_of(packet).to_be_bytes());
            }
            if has_offsets {
                trun.extend_from_slice(&timing.offsets[i].to_be_bytes());
            }
        }
        // Version 1 counts composition offsets as signed.
        traf.extend_from_slice(&full_box(b"trun", 1, trun_flags, &trun));

        if matches!(self.writer.setup, Setup::Opus(_)) {
            // Entry 1 of `moov`'s `sgpd`, or entry 1 of this `traf`'s own,
            // which counts from 0x10001, when these packets are shorter.
            let roll = self.roll_distance();
            let is_own = roll > self.roll;
            let description = if is_own { 0x1_0001 } else { 1 };
            let [sgpd, sbgp] =
                boxes::roll_group_boxes(roll, self.pending.len() as u32, description);
            if is_own {
                traf.extend_from_slice(&sgpd);
            }
            traf.extend_from_slice(&sbgp);
        }
        bx(b"traf", &traf)
    }

    /// Note what the fragment that was just written held.
    fn wrote_run(
        &mut self,
        pending: &[Pending],
        timing: &RunTiming,
        moof_offset: u64,
        traf_number: u32,
    ) {
        let total: u64 = timing.durations.iter().map(|&d| u64::from(d)).sum();
        self.last_decode = timing.first_decode;
        self.next_decode = timing.first_decode + total;
        self.last_duration = timing.durations.last().copied().unwrap_or(0);
        self.latest = Duration::ZERO;
        for (i, packet) in pending.iter().enumerate() {
            // One place to start per fragment is enough for sound, where every
            // packet is a key frame.
            if packet.keyframe && (i == 0 || !self.writer.is_audio()) {
                let time = self.track_time(packet.pts).unwrap_or(0);
                self.entries.push(RandomAccess {
                    time: time.saturating_sub(u64::from(self.writer.pre_skip())),
                    moof_offset,
                    traf_number,
                    sample_number: (i + 1) as u32,
                });
            }
        }
    }
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, fields: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + fields.len());
    body.extend_from_slice(&(u32::from(version) << 24 | flags).to_be_bytes());
    body.extend_from_slice(fields);
    bx(fourcc, &body)
}
