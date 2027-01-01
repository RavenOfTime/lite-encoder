//! MP4 (ISOBMFF) muxers: H.264, H.265, AV1 and VP9 video, AAC, Opus, FLAC,
//! AC-3 and E-AC-3 audio.
//!
//! [`Mp4Muxer`] writes a plain file: `ftyp`, the samples in `mdat`, then
//! `moov` at [`Mp4Muxer::finalize`] — the sample table (`stts`/`stsz`/`stco`/
//! `stss`) cannot be built until every sample's size, timestamp and chunk
//! offset is known, so a file that was never finalized can't be played. Made
//! with [`Mp4Muxer::new_seekable`] it writes each sample as it arrives and
//! goes back only to fill in the size of `mdat`; made with [`Mp4Muxer::new`]
//! it keeps every sample in memory, because then `out` can't go back.
//! [`Mp4Muxer::finalize_index_first`] puts `moov` in front of the samples, so
//! that a player on the other side of a slow line can start at once.
//!
//! [`FragmentedMp4Muxer`] never goes back and never keeps more than one
//! fragment, and what it has written so far can be played.
//!
//! H.264 video requires an `avcC` record in `extra_data` (see
//! [`crate::codec::h264::avcc`]), H.265 an `hvcC` record and AV1 an `av1C`
//! record. VP9 needs none. AAC's `extra_data` must be an `AudioSpecificConfig`
//! (see [`crate::codec::aac::AudioSpecificConfig`]) and is written inside
//! `esds`; Opus's must be an `OpusHead`, written as `dOps`, and FLAC's the
//! start of a FLAC file up to its first frame, written as `dfLa`. AC-3 and
//! E-AC-3 need none: `dac3` and `dec3` repeat what the first packet says.

mod about;
mod ac3;
pub(crate) mod av1;
mod boxes;
mod fragment;
pub(crate) mod opus;
mod pcm;
mod texts;
mod timecodes;
mod track;
pub(crate) mod vp9;

pub use fragment::{FragmentOptions, FragmentedMp4Muxer};

use super::Trim;
use crate::media::tags::ilst;
use crate::media::{Codec, Metadata, Packet, Timecode, Track, TrackId, TrackKind};
use crate::subtitle::{Format, SubtitleTrack};
use crate::Error;
use about::{chapter_sample, chapter_trak, creation_time, Naming, CHAPTER_TIMESCALE};
use boxes::{bx, Edit, SampleSummary, TrakHeader, MOVIE_TIMESCALE};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::time::Duration;
use texts::TextTrack;
use timecodes::Counted;
use track::{Setup, TrackWriter};

/// Most sample bytes one `mdat` can hold: its 32-bit size counts its header.
const MAX_MDAT_PAYLOAD: u64 = u32::MAX as u64 - 8;

/// How much is moved at a time to make room for `moov`.
const MOVE_BLOCK: u64 = 1 << 20;

struct Sample {
    /// Where its bytes start in the file.
    offset: u64,
    size: u32,
    /// Presentation time in the track's timescale.
    pts_ticks: u64,
    /// How long a sound packet lasts, in the same ticks; 0 for a picture.
    length: u32,
    keyframe: bool,
}

struct TrackBuf {
    writer: TrackWriter,
    samples: Vec<Sample>,
    /// Earliest packet PTS on this track, in nanoseconds.
    start: Option<Duration>,
    /// Pictures before this are only there for later ones to build on.
    hidden_until: Option<Duration>,
}

/// Decode and composition timing for one track, in its own timescale.
struct TrackTiming {
    /// How long each sample lasts, in decode order: the `stts` deltas.
    deltas: Vec<u32>,
    /// Sum of the `stts` deltas: the track's media duration.
    stts_duration: u64,
    /// Largest `dts - pts` over the track, or 0 when none is positive.
    shift: u64,
    /// Per-sample composition offsets, `pts + shift - dts`.
    offsets: Vec<u32>,
}

impl TrackTiming {
    fn has_composition_offsets(&self) -> bool {
        self.offsets.iter().any(|&offset| offset != 0)
    }
}

impl TrackBuf {
    fn timing(&self) -> Result<TrackTiming, Error> {
        let mut dts: Vec<u64> = self.samples.iter().map(|s| s.pts_ticks).collect();
        dts.sort_unstable();
        let mut deltas = Vec::with_capacity(dts.len());
        for pair in dts.windows(2) {
            deltas.push(
                u32::try_from(pair[1] - pair[0])
                    .map_err(|_| Error::Mux("sample duration overflows u32".into()))?,
            );
        }
        // The last sample has no next timestamp to derive a duration from.
        // A sound packet's length is known; a picture repeats the one before,
        // and a single one lasts as long as at 25 pictures a second, since
        // players skip what lasts no time at all.
        if let Some(last) = self.samples.last() {
            deltas.push(if self.writer.is_audio() {
                // The edit list can only say it in milliseconds, so padding
                // shorter than the packet is taken off here as well.
                let padding = self.writer.trim.end;
                last.length - if padding < last.length { padding } else { 0 }
            } else {
                deltas.last().copied().unwrap_or(self.writer.timescale / 25)
            });
        }
        let stts_duration = deltas.iter().map(|&delta| u64::from(delta)).sum();
        let shift = self
            .samples
            .iter()
            .zip(&dts)
            .map(|(sample, &dts)| dts.saturating_sub(sample.pts_ticks))
            .max()
            .unwrap_or(0);
        let mut offsets = Vec::with_capacity(self.samples.len());
        for (sample, &dts) in self.samples.iter().zip(&dts) {
            let offset = sample
                .pts_ticks
                .checked_add(shift)
                .and_then(|t| t.checked_sub(dts))
                .ok_or_else(|| Error::Mux("composition offset overflows".into()))?;
            offsets.push(
                u32::try_from(offset)
                    .map_err(|_| Error::Mux("composition offset overflows u32".into()))?,
            );
        }
        Ok(TrackTiming {
            deltas,
            stts_duration,
            shift,
            offsets,
        })
    }

    /// When this track starts to be heard or seen: its first packet, or after
    /// the samples that only warm up its decoder.
    fn audible_start(&self) -> Option<Duration> {
        let pre_skip = Duration::from_secs(u64::from(self.pre_skip())) / self.writer.timescale;
        self.start.map(|start| start.saturating_add(pre_skip))
    }

    /// Ticks at the start of the track that are only there for the decoder, and
    /// which an edit list has to skip.
    fn pre_skip(&self) -> u32 {
        let (Some(until), Some(start)) = (self.hidden_until, self.start) else {
            return self.writer.pre_skip();
        };
        let ticks = until.saturating_sub(start).as_nanos() * u128::from(self.writer.timescale);
        u32::try_from((ticks + 500_000_000) / 1_000_000_000).unwrap_or(u32::MAX)
    }
}

/// Move the bytes at `range` towards the end of `file` by `distance`, the last
/// ones first, so that none is overwritten before it is read.
fn move_back(
    file: &mut (impl Read + Write + Seek),
    range: std::ops::Range<u64>,
    distance: u64,
) -> io::Result<()> {
    let mut block = vec![0; MOVE_BLOCK.min(range.end - range.start) as usize];
    let mut end = range.end;
    while end > range.start {
        let start = end.saturating_sub(MOVE_BLOCK).max(range.start);
        let part = &mut block[..(end - start) as usize];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(part)?;
        file.seek(SeekFrom::Start(start + distance))?;
        file.write_all(part)?;
        end = start;
    }
    Ok(())
}

/// Writes a plain MP4 file. See the [module documentation](self).
pub struct Mp4Muxer<W: Write> {
    out: W,
    /// How to move `out`, when [`Self::new_seekable`] made this muxer. The
    /// samples are written as they arrive then, and kept in `mdats` otherwise.
    seek: Option<fn(&mut W, SeekFrom) -> io::Result<u64>>,
    /// Where in `out` the file starts.
    origin: u64,
    tracks: Vec<TrackBuf>,
    about: Metadata,
    texts: Vec<TextTrack>,
    /// The names of the chapters, once they are written.
    chapters: Vec<Sample>,
    /// The timecodes, once they are written.
    timecodes: Vec<Counted>,
    /// Packet bytes of each `mdat` in arrival order, kept as `Bytes` so
    /// cloning is cheap. Empty lists when they have been written already.
    mdats: Vec<Vec<bytes::Bytes>>,
    /// Where in the file the last `mdat` starts, and the next sample goes.
    mdat_start: u64,
    position: u64,
    finalized: bool,
    /// Whether it is a QuickTime file, which has other names for some sound and pictures.
    is_quicktime: bool,
    /// See [`Self::set_brand`].
    brand: Option<[u8; 4]>,
}

impl<W: Write + Seek> Mp4Muxer<W> {
    /// A muxer that writes each sample to `out` as it arrives, and goes back
    /// only to fill in the size of `mdat`. It keeps no packets, only a few
    /// bytes about each.
    ///
    /// The file starts where `out` is now, and holds the same bytes that
    /// [`Self::new`] writes.
    pub fn new_seekable(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::new(out, tracks)?.seekable()
    }

    /// The same for a QuickTime file, `.mov`. That is an MP4 file but for how it
    /// describes sound that isn't compressed, and pictures that are JPEG or PNG files.
    pub fn quicktime_seekable(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::quicktime(out, tracks)?.seekable()
    }

    /// The same for a file that has no tracks but the subtitles that are added to it.
    pub fn only_subtitles(out: W) -> Result<Self, Error> {
        Self::with_any(out, Vec::new(), false)?.seekable()
    }

    fn seekable(self) -> Result<Self, Error> {
        let mut muxer = self;
        muxer.origin = muxer.out.stream_position()?;
        muxer.seek = Some(|out, to| out.seek(to));
        let ftyp = muxer.ftyp();
        muxer.out.write_all(&ftyp)?;
        muxer.write_mdat_header(0)?;
        Ok(muxer)
    }
}

impl<W: Write> Mp4Muxer<W> {
    /// A muxer for an `out` that can't go back, such as a pipe: it keeps
    /// every packet in memory until [`Self::finalize`].
    pub fn new(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        if tracks.is_empty() {
            return Err(Error::Mux("an MP4 file needs at least one track".into()));
        }
        Self::with_any(out, tracks, false)
    }

    /// The same for a QuickTime file; see [`Self::quicktime_seekable`].
    pub fn quicktime(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        if tracks.is_empty() {
            return Err(Error::Mux("a QuickTime file needs at least one track".into()));
        }
        // Without such sound or pictures the two are the same, and more programs know the
        // other name.
        let is_other = tracks.iter().any(|track| {
            let is_still = matches!(track.codec, Codec::Mjpeg | Codec::Png);
            track.codec.sample_bytes().is_some() || is_still
        });
        Self::with_any(out, tracks, is_other)
    }

    fn with_any(out: W, tracks: Vec<Track>, is_quicktime: bool) -> Result<Self, Error> {
        let mut bufs = Vec::with_capacity(tracks.len());
        for track in tracks {
            pcm::check(&track, is_quicktime)?;
            bufs.push(TrackBuf {
                writer: TrackWriter::new(track)?,
                samples: Vec::new(),
                start: None,
                hidden_until: None,
            });
        }
        let mut muxer = Mp4Muxer {
            out,
            seek: None,
            origin: 0,
            tracks: bufs,
            about: Metadata::default(),
            texts: Vec::new(),
            chapters: Vec::new(),
            timecodes: Vec::new(),
            mdats: vec![Vec::new()],
            mdat_start: 0,
            position: 0,
            finalized: false,
            is_quicktime,
            brand: None,
        };
        muxer.mdat_start = muxer.ftyp().len() as u64;
        muxer.position = muxer.mdat_start + 8;
        Ok(muxer)
    }

    fn ftyp(&self) -> Vec<u8> {
        boxes::ftyp_box(self.tracks.iter().map(|t| &t.writer), false, self.is_quicktime, self.brand)
    }

    /// Say that the file is of a certain kind, such as `M4A ` for the sound that Apple's
    /// programs play, or `3gp6`. This comes before the first packet.
    pub fn set_brand(&mut self, brand: [u8; 4]) -> Result<(), Error> {
        if self.position != self.mdat_start + 8 {
            return Err(Error::Mux("the brand of an MP4 file comes before its packets".into()));
        }
        self.brand = Some(brand);
        let ftyp = self.ftyp();
        self.mdat_start = ftyp.len() as u64;
        self.position = self.mdat_start + 8;
        if let Some(seek) = self.seek {
            seek(&mut self.out, SeekFrom::Start(self.origin))?;
            self.out.write_all(&ftyp)?;
            self.write_mdat_header(0)?;
        }
        Ok(())
    }

    /// What the file is to say about itself.
    pub fn set_metadata(&mut self, metadata: Metadata) {
        self.about = metadata;
    }

    /// Whether the file can have subtitles in this format.
    pub fn takes_subtitles(&self, format: &Format) -> bool {
        *format == Format::MovText
    }

    /// Adds a track of subtitles. Has to come before the first packet. One without cues is
    /// left out.
    pub fn add_subtitles(&mut self, track: SubtitleTrack) -> Result<(), Error> {
        if self.finalized || self.tracks.iter().any(|track| !track.samples.is_empty()) {
            return Err(Error::Mux("subtitles have to come before the first packet".into()));
        }
        self.texts.push(TextTrack::new(track)?);
        Ok(())
    }

    /// Leaves out the subtitles that aren't in the file yet: it ends before their time.
    pub fn end_subtitles(&mut self) {
        self.texts.iter_mut().for_each(TextTrack::end);
    }

    /// Store a sample: in `out` after [`Self::new_seekable`], else in memory
    /// until [`Self::finalize`].
    pub fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::Mux("muxer already finalized".into()));
        }
        let index = self
            .tracks
            .iter()
            .position(|t| t.writer.track.id == pkt.track)
            .ok_or_else(|| Error::Mux(format!("unknown track {:?}", pkt.track)))?;
        self.write_texts(Some(pkt.pts))?;
        match self.tracks[index].writer.gather(pkt) {
            Some(whole) => self.write_sample(index, &whole),
            None => Ok(()),
        }
    }

    fn write_sample(&mut self, index: usize, pkt: &Packet) -> Result<(), Error> {
        let buf = &mut self.tracks[index];
        if buf.samples.len() >= u32::MAX as usize {
            return Err(Error::Mux("a track holds at most 4294967295 packets".into()));
        }
        let prepared = buf.writer.prepare(pkt)?;
        let sample = Sample {
            offset: 0,
            size: 0,
            pts_ticks: prepared.pts,
            length: prepared.length,
            keyframe: pkt.keyframe,
        };
        let sample = self.store(prepared.data, sample)?;

        let buf = &mut self.tracks[index];
        buf.start = Some(match buf.start {
            Some(start) => start.min(pkt.pts),
            None => pkt.pts,
        });
        buf.samples.push(sample);
        Ok(())
    }

    /// The subtitles that are shown before `time`, or all of them.
    fn write_texts(&mut self, time: Option<Duration>) -> Result<(), Error> {
        let has_begun = self.tracks.iter().any(|track| track.start.is_some());
        if time.is_some() && !has_begun {
            return Ok(());
        }
        let first = self.start();
        for n in 0..self.texts.len() {
            while let Some(data) = self.texts[n].next_before(time, first) {
                let empty =
                    Sample { offset: 0, size: 0, pts_ticks: 0, length: 0, keyframe: true };
                let sample = self.store(data, empty)?;
                self.texts[n].stored(sample);
            }
        }
        Ok(())
    }

    /// Puts the bytes of a sample behind the others, and gives the sample with its
    /// place.
    fn store(&mut self, data: bytes::Bytes, sample: Sample) -> Result<Sample, Error> {
        let size = data.len() as u64;
        if size > MAX_MDAT_PAYLOAD {
            return Err(Error::Mux(format!(
                "a packet of {size} bytes is too large for an MP4 file"
            )));
        }
        // An `mdat` has a 32-bit size. When this sample doesn't fit, close it
        // and start another: a file may have several, and nothing that is
        // written already moves.
        if self.position - self.mdat_start - 8 + size > MAX_MDAT_PAYLOAD {
            self.finish_mdat()?;
            self.mdat_start = self.position;
            self.position += 8;
            self.mdats.push(Vec::new());
            if self.seek.is_some() {
                self.write_mdat_header(0)?;
            }
        }
        if self.seek.is_some() {
            self.out.write_all(&data)?;
        } else if let Some(mdat) = self.mdats.last_mut() {
            mdat.push(data);
        }
        let offset = self.position;
        self.position += size;
        // `size` is at most `MAX_MDAT_PAYLOAD`.
        Ok(Sample { offset, size: size as u32, ..sample })
    }

    /// Write the names of the chapters behind the last packet.
    fn write_chapters(&mut self) -> Result<(), Error> {
        self.about = std::mem::take(&mut self.about).counted_from(self.start());
        for chapter in std::mem::take(&mut self.about.chapters) {
            let ticks = chapter.start.as_nanos() * u128::from(CHAPTER_TIMESCALE);
            let sample = Sample {
                offset: 0,
                size: 0,
                pts_ticks: u64::try_from((ticks + 500_000_000) / 1_000_000_000).unwrap_or(u64::MAX),
                length: 0,
                keyframe: true,
            };
            let sample = self.store(chapter_sample(&chapter).into(), sample)?;
            self.chapters.push(sample);
            self.about.chapters.push(chapter);
        }
        Ok(())
    }

    /// Write the timecodes that video tracks have behind the last packet.
    fn write_timecodes(&mut self) -> Result<(), Error> {
        let of_file = self.about.tags.get("timecode").and_then(Timecode::parse);
        for index in 0..self.tracks.len() {
            let track = &self.tracks[index];
            let of_track = self.about.tracks.get(index).and_then(|info| info.timecode);
            let Some(timecode) = of_file.or(of_track).filter(|_| !track.writer.is_audio()) else {
                continue;
            };
            let counted = Counted::new(index, timecode, &track.timing()?, track.writer.timescale);
            if let Some(mut counted) = counted {
                counted.sample = self.store(counted.data().to_vec().into(), counted.sample)?;
                self.timecodes.push(counted);
            }
        }
        if !self.timecodes.is_empty() {
            self.about.tags.remove("timecode");
        }
        Ok(())
    }

    /// When the first track starts to be heard or seen.
    fn start(&self) -> Duration {
        self.tracks.iter().filter_map(TrackBuf::audible_start).min().unwrap_or(Duration::ZERO)
    }

    /// Say how much at the ends of a sound track is not meant to be heard.
    /// For an Opus track this replaces the pre-skip in its header.
    pub fn set_trim(&mut self, track: TrackId, trim: Trim) -> Result<(), Error> {
        let writer = self.sound_writer(track)?;
        writer.trim = trim;
        Ok(())
    }

    /// Say that the pictures of a track before `time`, which is on the packets'
    /// timeline, are only there for later ones to build on. A player decodes
    /// them, but starts with the picture at `time`.
    pub fn hide_before(&mut self, track: TrackId, time: Duration) -> Result<(), Error> {
        let video = self
            .tracks
            .iter_mut()
            .find(|t| t.writer.track.id == track && !t.writer.is_audio())
            .ok_or_else(|| Error::Mux(format!("no video track {track:?}")))?;
        video.hidden_until = Some(time);
        Ok(())
    }

    /// Replace a sound track's setup data, when its encoder only knows all of
    /// it at the end.
    pub fn set_extra_data(&mut self, track: TrackId, extra_data: Vec<u8>) -> Result<(), Error> {
        self.sound_writer(track)?.set_extra_data(extra_data)
    }

    fn sound_writer(&mut self, track: TrackId) -> Result<&mut TrackWriter, Error> {
        self.tracks
            .iter_mut()
            .map(|t| &mut t.writer)
            .find(|writer| writer.track.id == track && writer.is_audio())
            .ok_or_else(|| Error::Mux(format!("no sound track {track:?}")))
    }

    fn write_mdat_header(&mut self, size: u32) -> Result<(), Error> {
        self.out.write_all(&size.to_be_bytes())?;
        self.out.write_all(b"mdat")?;
        Ok(())
    }

    /// Fill in the size of the last `mdat` when its samples are written
    /// already. Until then it is 0, which means "to the end of the file".
    fn finish_mdat(&mut self) -> Result<(), Error> {
        let Some(seek) = self.seek else {
            return Ok(());
        };
        // `write_packet` keeps this within 32 bits.
        let size = (self.position - self.mdat_start) as u32;
        seek(&mut self.out, SeekFrom::Start(self.origin + self.mdat_start))?;
        self.out.write_all(&size.to_be_bytes())?;
        seek(&mut self.out, SeekFrom::Start(self.origin + self.position))?;
        Ok(())
    }

    /// No-op: nothing can be played before [`Self::finalize`].
    pub fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// Write what is still missing, `moov` last, and report the total byte
    /// count.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.write_open_samples()?;
        self.write_texts(None)?;
        self.write_chapters()?;
        self.write_timecodes()?;
        let moov = self.moov()?;
        if self.seek.is_some() {
            self.finish_mdat()?;
        } else {
            let ftyp = self.ftyp();
            self.out.write_all(&ftyp)?;
            self.write_mdats()?;
        }
        self.out.write_all(&moov)?;
        self.out.flush()?;
        self.finalized = true;
        Ok(self.position + moov.len() as u64)
    }

    /// Like [`Self::finalize`], but with `moov` in front of the samples.
    ///
    /// After [`Self::new_seekable`] the samples are where it has to go, so all
    /// of them are moved: `file` must be what `out` writes to, open for
    /// reading and writing. Nothing is done to it after [`Self::new`].
    pub fn finalize_index_first(
        mut self,
        file: &mut (impl Read + Write + Seek),
    ) -> Result<u64, Error> {
        self.write_open_samples()?;
        self.write_texts(None)?;
        self.write_chapters()?;
        self.write_timecodes()?;
        let ftyp = self.ftyp();
        let front = ftyp.len() as u64;
        // `moov` holds the samples' places, which depend on its own size: a
        // place above 4 GB takes more bytes. It only ever gets larger, so this
        // ends.
        let mut moved = 0;
        let moov = loop {
            let moov = self.moov()?;
            let size = moov.len() as u64;
            if size == moved {
                break moov;
            }
            let samples = self.tracks.iter_mut().flat_map(|track| &mut track.samples);
            let texts = self.texts.iter_mut().flat_map(TextTrack::samples);
            let counted = self.timecodes.iter_mut().map(|counted| &mut counted.sample);
            for sample in samples.chain(texts).chain(&mut self.chapters).chain(counted) {
                sample.offset = sample.offset - moved + size;
            }
            moved = size;
        };
        self.finalized = true;
        if self.seek.is_some() {
            self.finish_mdat()?;
            self.out.flush()?;
            let end = self.origin + self.position;
            move_back(file, self.origin + front..end, moved)?;
            file.seek(SeekFrom::Start(self.origin + front))?;
            file.write_all(&moov)?;
            file.seek(SeekFrom::Start(end + moved))?;
            file.flush()?;
        } else {
            self.out.write_all(&ftyp)?;
            self.out.write_all(&moov)?;
            self.write_mdats()?;
            self.out.flush()?;
        }
        Ok(self.position + moved)
    }

    /// Write what still waited for more of its sample.
    fn write_open_samples(&mut self) -> Result<(), Error> {
        for index in 0..self.tracks.len() {
            if let Some(rest) = self.tracks[index].writer.take_open() {
                self.write_sample(index, &rest)?;
            }
        }
        Ok(())
    }

    /// Write the samples that were kept in memory.
    fn write_mdats(&mut self) -> Result<(), Error> {
        for mdat in std::mem::take(&mut self.mdats) {
            let payload: usize = mdat.iter().map(bytes::Bytes::len).sum();
            // `write_packet` keeps this within 32 bits.
            self.write_mdat_header((payload + 8) as u32)?;
            for data in &mdat {
                self.out.write_all(data)?;
            }
        }
        Ok(())
    }

    fn moov(&self) -> Result<Vec<u8>, Error> {
        let file_start = self.start();
        let texts = self.texts.iter().filter(|text| !text.is_empty());
        let text_count = texts.clone().count() as u32;
        if self.tracks.is_empty() && text_count == 0 {
            return Err(Error::Mux("an MP4 file needs at least one track".into()));
        }
        let first_text = self.tracks.len() as u32 + 1;
        let next_id = first_text + text_count;
        let are_sound = self.tracks.iter().map(|t| t.writer.is_audio());
        let chapters = (!self.chapters.is_empty()).then_some(next_id);
        let mut namings = Naming::of_all(&self.about, are_sound, chapters);
        let first_timecode = next_id + u32::from(chapters.is_some());
        for (id, counted) in (first_timecode..).zip(&self.timecodes) {
            namings[counted.of].timecode = Some(id);
        }
        let mut timecodes = (first_timecode..).zip(&self.timecodes).peekable();
        let mut timecode_traks = Vec::new();
        let mut traks = Vec::new();
        let mut duration = 0;
        for (i, t) in self.tracks.iter().enumerate() {
            let timing = t.timing()?;
            let empty = empty_edit_ms(t.audible_start(), file_start)?;
            let pre_skip = t.pre_skip();
            // Padding that no sample's duration could be cut short by.
            let last = t.samples.last().map_or(0, |last| last.length);
            let padding = if t.writer.trim.end < last { 0 } else { t.writer.trim.end };
            let played = playing_time(&timing, pre_skip, padding, t.writer.timescale)?;
            let total = empty
                .checked_add(played)
                .ok_or_else(|| Error::Mux("track duration overflows".into()))?;
            duration = duration.max(total);

            // An optional leading empty edit for a track that starts after the
            // file, then the normal entry. Its `media_time` is the shift that
            // moved every composition time into place, plus the samples that
            // only warm up the decoder.
            let media_time = timing
                .shift
                .checked_add(u64::from(pre_skip))
                .and_then(|time| i64::try_from(time).ok())
                .ok_or_else(|| Error::Mux("edit list media_time overflows".into()))?;
            let mut edits = Vec::new();
            if empty > 0 {
                edits.push(Edit {
                    duration: empty,
                    media_time: -1,
                });
            }
            let is_opus = matches!(t.writer.setup, Setup::Opus(_));
            let is_trimmed = is_opus || t.writer.trim != Trim::default();
            if empty > 0 || timing.has_composition_offsets() || media_time != 0 || is_trimmed {
                edits.push(Edit {
                    duration: played,
                    media_time,
                });
            }
            let header = TrakHeader {
                id: (i + 1) as u32,
                movie_duration: total,
                media_duration: timing.stts_duration,
                edits,
            };
            if let Some((id, counted)) = timecodes.next_if(|(_, counted)| counted.of == i) {
                let (times, lasts) = ((empty, played), timing.stts_duration);
                timecode_traks.extend(counted.trak(id, times, lasts, self.is_quicktime));
            }
            let entry = boxes::sample_entry(&t.writer, &summary(t, &timing), self.is_quicktime)?;
            traks.extend_from_slice(&boxes::trak_box(
                &t.writer,
                &header,
                &namings[i],
                &entry,
                &sample_tables(t, &timing)?,
            ));
        }
        let kinds = self.tracks.iter().map(|t| &t.writer.track.kind);
        let picture = kinds.clone().find(|kind| matches!(kind, TrackKind::Video { .. }));
        for (id, text) in (first_text..).zip(texts) {
            let (trak, length) = text.trak(id, file_start, picture);
            traks.extend(trak);
            duration = duration.max(length);
        }
        if let Some(last) = self.about.chapters.last() {
            let end = u64::try_from(last.end.as_millis()).unwrap_or(u64::MAX);
            let end = if last.end == Duration::MAX { duration } else { end };
            traks.extend(chapter_trak(next_id, &self.chapters, end, duration));
        }
        traks.extend(timecode_traks);
        let next_id = first_timecode + self.timecodes.len() as u32;
        let mut b = boxes::mvhd_box(duration, creation_time(&self.about), next_id);
        b.extend_from_slice(&traks);
        b.extend_from_slice(&ilst::write(&self.about));
        Ok(bx(b"moov", &b))
    }
}

/// How long the track plays between its first `pre_skip` and its last
/// `padding` ticks, in the movie timescale. Rounded to the nearest, or up when
/// there is a `pre_skip`: then the edit list always applies, and must not end
/// before the last sample.
fn playing_time(
    timing: &TrackTiming,
    pre_skip: u32,
    padding: u32,
    timescale: u32,
) -> Result<u64, Error> {
    let hidden = u64::from(pre_skip) + u64::from(padding);
    let ticks = timing.stts_duration.saturating_sub(hidden);
    let scaled = u128::from(ticks) * u128::from(MOVIE_TIMESCALE);
    let timescale = u128::from(timescale);
    let movie = if pre_skip > 0 {
        scaled.div_ceil(timescale)
    } else {
        (scaled + timescale / 2) / timescale
    };
    u64::try_from(movie).map_err(|_| Error::Mux("track duration overflows".into()))
}

fn empty_edit_ms(track_start: Option<Duration>, file_start: Duration) -> Result<u64, Error> {
    let Some(start) = track_start else {
        return Ok(0);
    };
    let diff = start.saturating_sub(file_start).as_nanos();
    let ms = diff
        .checked_add(500_000)
        .ok_or_else(|| Error::Mux("edit list duration overflows".into()))?
        / 1_000_000;
    u64::try_from(ms).map_err(|_| Error::Mux("edit list duration overflows".into()))
}

fn summary(t: &TrackBuf, timing: &TrackTiming) -> SampleSummary {
    let total_bytes: u128 = t.samples.iter().map(|s| u128::from(s.size)).sum();
    let duration = u128::from(timing.stts_duration);
    let timescale = u128::from(t.writer.timescale);
    // A byte count times 8 and a 32-bit rate stays far below 128 bits.
    let bitrate = (total_bytes * 8 * timescale).checked_div(duration).unwrap_or(0);
    SampleSummary {
        bitrate: u32::try_from(bitrate).unwrap_or(u32::MAX),
        count: t.samples.len() as u64,
        milliseconds: u64::try_from(duration * 1000 / timescale).unwrap_or(u64::MAX),
    }
}

/// Everything in `stbl` after `stsd`.
fn sample_tables(t: &TrackBuf, timing: &TrackTiming) -> Result<Vec<u8>, Error> {
    if let Setup::Samples(width) = t.writer.setup {
        let mut b = pcm::sample_tables(&t.samples, width)?;
        b.extend_from_slice(&chunk_offset_box(&t.samples));
        return Ok(b);
    }
    let mut b = bx(b"stts", &stts_body(&timing.deltas));
    if timing.has_composition_offsets() {
        b.extend_from_slice(&bx(b"ctts", &ctts_body(&timing.offsets)));
    }
    b.extend_from_slice(&bx(b"stsc", &stsc_body(t.samples.len())));
    b.extend_from_slice(&bx(b"stsz", &stsz_body(&t.samples)));
    b.extend_from_slice(&chunk_offset_box(&t.samples));
    // Every sound packet is a sync sample, which is what no `stss` means.
    if !t.writer.is_audio() {
        if let Some(stss) = stss_body(&t.samples) {
            b.extend_from_slice(&bx(b"stss", &stss));
        }
    }
    if matches!(t.writer.setup, Setup::Opus(_)) {
        let shortest = t.samples.iter().map(|s| s.length).min();
        let distance = opus::roll_packets(shortest.unwrap_or(opus::USUAL_PACKET));
        for group_box in boxes::roll_group_boxes(distance, t.samples.len() as u32, 1) {
            b.extend_from_slice(&group_box);
        }
    }
    Ok(b)
}

/// `sample_count, sample_delta` pairs, compressed into runs of equal deltas.
fn stts_body(deltas: &[u32]) -> Vec<u8> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &delta in deltas {
        match runs.last_mut() {
            Some((count, d)) if *d == delta => *count += 1,
            _ => runs.push((1, delta)),
        }
    }
    stts_runs(&runs)
}

fn stts_runs(runs: &[(u32, u32)]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&(runs.len() as u32).to_be_bytes());
    for &(count, delta) in runs {
        b.extend_from_slice(&count.to_be_bytes());
        b.extend_from_slice(&delta.to_be_bytes());
    }
    b
}

/// `sample_count, sample_offset` pairs, version 0, compressed into runs of
/// equal offsets.
fn ctts_body(offsets: &[u32]) -> Vec<u8> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &offset in offsets {
        match runs.last_mut() {
            Some((count, o)) if *o == offset => *count += 1,
            _ => runs.push((1, offset)),
        }
    }

    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes()); // version 0, flags 0
    b.extend_from_slice(&(runs.len() as u32).to_be_bytes());
    for (count, offset) in runs {
        b.extend_from_slice(&count.to_be_bytes());
        b.extend_from_slice(&offset.to_be_bytes());
    }
    b
}

/// One sample per chunk, so a single entry covers every chunk.
fn stsc_body(sample_count: usize) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes());
    if sample_count == 0 {
        b.extend_from_slice(&0u32.to_be_bytes());
        return b;
    }
    b.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    b.extend_from_slice(&1u32.to_be_bytes()); // first_chunk
    b.extend_from_slice(&1u32.to_be_bytes()); // samples_per_chunk
    b.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index
    b
}

fn stsz_body(samples: &[Sample]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes()); // sample_size=0: sizes vary, listed below
    b.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for s in samples {
        b.extend_from_slice(&s.size.to_be_bytes());
    }
    b
}

/// `stco`, or `co64` when an offset doesn't fit in 32 bits. One sample per
/// chunk, so a chunk's offset is exactly its sample's offset.
fn chunk_offset_box(samples: &[Sample]) -> Vec<u8> {
    // Samples are stored in the order they came, so the last has the largest
    // offset.
    let last = samples.last().map_or(0, |s| s.offset);
    let is_wide = last > u64::from(u32::MAX);
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for s in samples {
        if is_wide {
            b.extend_from_slice(&s.offset.to_be_bytes());
        } else {
            b.extend_from_slice(&(s.offset as u32).to_be_bytes());
        }
    }
    bx(if is_wide { b"co64" } else { b"stco" }, &b)
}

/// `None` when every sample is a sync sample: an absent `stss` means exactly
/// that, per spec, so an all-keyframe track (a still-image-only clip, or a
/// single-sample file) needs no box at all.
fn stss_body(samples: &[Sample]) -> Option<Vec<u8>> {
    if samples.iter().all(|s| s.keyframe) {
        return None;
    }
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes());
    let keyframes: Vec<u32> = samples
        .iter()
        .enumerate()
        .filter(|(_, s)| s.keyframe)
        .map(|(i, _)| (i + 1) as u32)
        .collect();
    b.extend_from_slice(&(keyframes.len() as u32).to_be_bytes());
    for k in keyframes {
        b.extend_from_slice(&k.to_be_bytes());
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{Colour, Display, PixelAspect, Rotation, TrackId, TrackKind};
    use std::time::Duration;

    fn h264_track() -> Track {
        Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 1920,
                height: 1080,
                display: Display::default(),
            },
            extra_data: vec![1, 0x64, 0, 0x1f, 0xff, 0xe1, 0, 1, 0x67, 1, 0, 1, 0x68],
        }
    }

    fn pkt(ms: u64, key: bool, data: &[u8]) -> Packet {
        Packet {
            track: TrackId(1),
            pts: Duration::from_millis(ms),
            keyframe: key,
            data: bytes::Bytes::copy_from_slice(data),
        }
    }

    fn avcc_extra(aspect: Option<(u16, u16)>) -> Vec<u8> {
        use crate::codec::h264::{annexb::test_sps::sps_stream_with_aspect, avcc};
        let mut sets =
            sps_stream_with_aspect(Some((false, Some((1, 1, 1)))), aspect);
        sets.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE]);
        avcc::parameter_set_record(&sets).unwrap()
    }

    fn video_track_with_aspect(
        aspect: PixelAspect,
        extra_data: Vec<u8>,
    ) -> Track {
        Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 352,
                height: 288,
                display: Display {
                    rotation: Rotation::None,
                    colour: Colour::default(),
                    pixel_aspect: aspect,
                },
            },
            extra_data,
        }
    }

    fn demuxed_pixel_aspect(bytes: &[u8]) -> PixelAspect {
        use crate::demux::{Demuxer, Mp4Demuxer};
        let demux = Mp4Demuxer::new(bytes).unwrap();
        match &demux.tracks()[0].kind {
            TrackKind::Video { display, .. } => display.pixel_aspect,
            TrackKind::Audio { .. } => panic!("expected video"),
        }
    }

    fn m_bytes(tracks: Vec<Track>, packets: &[(u64, bool, &[u8])]) -> Vec<u8> {
        use std::cell::RefCell;
        use std::rc::Rc;

        #[derive(Clone)]
        struct Shared(Rc<RefCell<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.borrow_mut().write(buf)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let sink = Shared(Rc::new(RefCell::new(Vec::new())));
        let mut m = Mp4Muxer::new(sink.clone(), tracks).unwrap();
        for &(ms, key, data) in packets {
            m.write_packet(&pkt(ms, key, data)).unwrap();
        }
        m.finalize().unwrap();
        let bytes = sink.0.borrow().clone();
        bytes
    }

    #[test]
    fn box_layout_is_ftyp_then_mdat_then_moov() {
        let out = m_bytes(
            vec![h264_track()],
            &[(0, true, &[1, 2, 3]), (40, false, &[4, 5])],
        );
        assert_eq!(&out[4..8], b"ftyp");
        let ftyp_size = u32::from_be_bytes(out[0..4].try_into().unwrap()) as usize;
        assert_eq!(&out[ftyp_size + 4..ftyp_size + 8], b"mdat");
    }

    #[test]
    fn rejects_non_h264_tracks() {
        let t = Track {
            id: TrackId(1),
            codec: Codec::Av1,
            kind: TrackKind::Video {
                width: 640,
                height: 480,
                display: Display::default(),
            },
            extra_data: vec![1],
        };
        assert!(Mp4Muxer::new(Vec::new(), vec![t]).is_err());
    }

    #[test]
    fn rejects_h264_tracks_without_avcc_extra_data() {
        let t = Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 640,
                height: 480,
                display: Display::default(),
            },
            extra_data: vec![],
        };
        assert!(Mp4Muxer::new(Vec::new(), vec![t]).is_err());
    }

    #[test]
    fn tracks_are_required() {
        assert!(Mp4Muxer::new(Vec::new(), vec![]).is_err());
    }

    #[test]
    fn mp4_round_trips_keep_16_11_and_40_33_pixel_aspects() {
        for aspect in [
            PixelAspect::new(16, 11).unwrap(),
            PixelAspect::new(40, 33).unwrap(),
        ] {
            let track = video_track_with_aspect(aspect, h264_track().extra_data);
            let out = m_bytes(vec![track], &[(0, true, &[1, 2, 3])]);
            assert!(out.windows(4).any(|w| w == b"pasp"));
            assert_eq!(demuxed_pixel_aspect(&out), aspect);
        }
    }

    #[test]
    fn a_square_track_with_a_non_square_sps_gets_pasp_1_1() {
        let track = video_track_with_aspect(
            PixelAspect::SQUARE,
            avcc_extra(Some((16, 11))),
        );
        let out = m_bytes(vec![track], &[(0, true, &[1, 2, 3])]);
        let pasp = out
            .windows(4)
            .position(|w| w == b"pasp")
            .expect("pasp box present");
        assert_eq!(
            u32::from_be_bytes(out[pasp + 4..pasp + 8].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_be_bytes(out[pasp + 8..pasp + 12].try_into().unwrap()),
            1
        );
        assert_eq!(demuxed_pixel_aspect(&out), PixelAspect::SQUARE);
    }

    #[test]
    fn a_square_track_with_a_square_or_silent_sps_gets_no_pasp() {
        for aspect in [Some((1, 1)), None] {
            let track =
                video_track_with_aspect(PixelAspect::SQUARE, avcc_extra(aspect));
            let out = m_bytes(vec![track], &[(0, true, &[1, 2, 3])]);
            assert!(
                !out.windows(4).any(|w| w == b"pasp"),
                "unexpected pasp for {aspect:?} SPS"
            );
        }
    }

    /// Read a file with one sound track back: the track, its packets, and
    /// the first and last sample that are heard.
    fn read_sound(file: &[u8]) -> (Track, Vec<Packet>, (i64, Option<i64>)) {
        use crate::audio::{decoded_rate, SampleClock};
        use crate::demux::{Demuxer, Mp4Demuxer};
        let mut demuxer = Mp4Demuxer::new(file).unwrap();
        let track = demuxer.tracks()[0].clone();
        let packets: Vec<Packet> =
            std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
        let clock = SampleClock::new(decoded_rate(&track), packets[0].pts);
        let audible = demuxer.audible(track.id);
        let heard = (
            clock.sample_at(audible.from),
            audible.to.map(|to| clock.sample_at(to)),
        );
        (track, packets, heard)
    }

    #[test]
    fn the_index_can_come_first() {
        // More than one block of 1 MiB to move, and samples of odd sizes.
        let packets: Vec<Packet> = (0..60u32)
            .map(|n| {
                let bytes: Vec<u8> = (0..50_001 + n * 7).map(|i| (i * 31 + n * 17) as u8).collect();
                pkt(u64::from(n) * 40, n % 25 == 0, &bytes)
            })
            .collect();
        let mut last = Mp4Muxer::new(Vec::new(), vec![h264_track()]).unwrap();
        let mut memory = Vec::new();
        let mut first = Mp4Muxer::new(&mut memory, vec![h264_track()]).unwrap();
        let name = format!("mp4-index-first-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut options = std::fs::File::options();
        let options = options.read(true).write(true).create(true).truncate(true);
        let mut file = options.open(&path).unwrap();
        // The file need not start where the storage does.
        file.write_all(b"before").unwrap();
        let out = io::BufWriter::new(file.try_clone().unwrap());
        let mut moved = Mp4Muxer::new_seekable(out, vec![h264_track()]).unwrap();
        for packet in &packets {
            last.write_packet(packet).unwrap();
            first.write_packet(packet).unwrap();
            moved.write_packet(packet).unwrap();
        }
        let size = last.finalize().unwrap();
        assert_eq!(first.finalize_index_first(&mut io::Cursor::new(Vec::new())).unwrap(), size);
        assert_eq!(moved.finalize_index_first(&mut file).unwrap(), size);
        let written = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(written.len() as u64, 6 + size);
        assert!(written[..6] == *b"before" && written[6..] == memory[..]);

        let place = |name: &[u8]| memory.windows(4).position(|bytes| bytes == name).unwrap();
        assert!(place(b"moov") < place(b"mdat"));
        use crate::demux::{Demuxer, Mp4Demuxer};
        let mut demuxer = Mp4Demuxer::new(&memory).unwrap();
        for packet in &packets {
            let read = demuxer.read_packet().unwrap().unwrap();
            assert_eq!((read.pts, read.keyframe), (packet.pts, packet.keyframe));
            assert!(read.data == packet.data);
        }
    }

    #[test]
    fn an_index_in_front_can_push_samples_over_4_gb() {
        let mut out = Vec::new();
        let mut muxer = Mp4Muxer::new(&mut out, vec![h264_track()]).unwrap();
        muxer.write_packet(&pkt(0, true, &[1, 2, 3])).unwrap();
        let far = u64::from(u32::MAX) - 100;
        muxer.tracks[0].samples[0].offset = far;
        muxer.finalize_index_first(&mut io::Cursor::new(Vec::new())).unwrap();
        let place = |name: &[u8]| out.windows(4).position(|bytes| bytes == name).unwrap();
        let (moov, table) = (place(b"moov"), place(b"co64") + 12);
        let size = u32::from_be_bytes(out[moov - 4..moov].try_into().unwrap());
        let offset = u64::from_be_bytes(out[table..table + 8].try_into().unwrap());
        assert_eq!(offset, far + u64::from(size));
    }

    #[test]
    fn trims_come_back_as_what_is_heard() {
        let track = Track {
            id: TrackId(1),
            codec: Codec::Aac,
            kind: TrackKind::Audio {
                sample_rate: 44_100,
                channels: 2,
            },
            extra_data: vec![0x12, 0x10],
        };
        for end in [0, 1, 500, 1023, 1024, 3000] {
            let trim = Trim { start: 1024, end };
            let mut file = Vec::new();
            let mut muxer = Mp4Muxer::new(&mut file, vec![track.clone()]).unwrap();
            for n in 0..10 {
                let pts = crate::audio::frames_to_time(n * 1024, 44_100);
                muxer.write_packet(&Packet { pts, ..pkt(0, true, &[0x21; 9]) }).unwrap();
            }
            muxer.set_trim(TrackId(1), trim).unwrap();
            muxer.finalize().unwrap();
            let (_, packets, heard) = read_sound(&file);
            assert_eq!(packets.len(), 10);
            assert_eq!(heard.0, 1024, "{end}");
            let error = heard.1.unwrap_or(10 * 1024) - (10 * 1024 - i64::from(end));
            // Whole packets of padding are only in the edit list, which counts
            // milliseconds.
            let limit = if end < 1024 { 0 } else { 44 };
            assert!((0..=limit).contains(&error), "{end}: {error} more");
        }
    }

    #[test]
    fn flac_goes_in_and_comes_out() {
        use crate::codec::flac::metadata;
        use crate::demux::{flac, Demuxer, FlacDemuxer};
        const FLAC: &[u8] = include_bytes!("../../../tests/fixtures/flac-s16-stereo-c8.flac");
        let mut source = FlacDemuxer::new(FLAC).unwrap();
        let whole = source.tracks()[0].clone();
        let info = metadata::read(&whole.extra_data).unwrap().stream_info;
        // As an encoder starts: it doesn't know the length and the MD5 yet.
        let mut unknown = info.clone();
        unknown.total_samples = 0;
        unknown.md5 = [0; 16];
        let track = Track {
            extra_data: flac::setup_data(&unknown, Some(0x3)),
            ..whole
        };

        let mut file = Vec::new();
        let mut muxer = Mp4Muxer::new(&mut file, vec![track]).unwrap();
        let mut packets = Vec::new();
        while let Some(packet) = source.read_packet().unwrap() {
            muxer.write_packet(&packet).unwrap();
            packets.push(packet);
        }
        let last = flac::setup_data(&info, Some(0x3));
        muxer.set_extra_data(TrackId(1), last.clone()).unwrap();
        muxer.finalize().unwrap();

        let (track, copies, heard) = read_sound(&file);
        assert_eq!((track.codec, track.extra_data), (Codec::Flac, last));
        assert_eq!(copies.len(), packets.len());
        for (copy, packet) in copies.iter().zip(&packets) {
            assert!(copy.data == packet.data, "{:?}", packet.pts);
            assert!(copy.pts.abs_diff(packet.pts) <= Duration::from_nanos(1));
        }
        assert_eq!(heard, (0, None));
    }

    #[test]
    fn hidden_pictures_are_in_the_file_but_not_shown() {
        use crate::demux::{Demuxer, Mp4Demuxer};
        // Shown in another order than stored, with 40 ms between them.
        let times = [100, 260, 180, 140, 220];
        for (hidden_until, shown_from) in [(100, 0), (180, 80), (220, 120)] {
            let mut file = Vec::new();
            let mut muxer = Mp4Muxer::new(&mut file, vec![h264_track()]).unwrap();
            for ms in times {
                muxer.write_packet(&pkt(ms, ms == 100, &[0, 0, 0, 1, 0x65])).unwrap();
            }
            muxer.hide_before(TrackId(1), Duration::from_millis(hidden_until)).unwrap();
            assert!(muxer.hide_before(TrackId(2), Duration::ZERO).is_err());
            muxer.finalize().unwrap();
            let mut demuxer = Mp4Demuxer::new(&file).unwrap();
            assert_eq!(
                demuxer.audible(TrackId(1)).from,
                Duration::from_millis(shown_from),
                "{hidden_until}"
            );
            for ms in times {
                let packet = demuxer.read_packet().unwrap().unwrap();
                assert_eq!(packet.pts, Duration::from_millis(ms - 100), "{hidden_until}");
            }
        }
    }

    #[test]
    fn only_sound_has_trims_and_late_setup_data() {
        let mut muxer = Mp4Muxer::new(Vec::new(), vec![h264_track()]).unwrap();
        assert!(muxer.set_trim(TrackId(1), Trim { start: 1, end: 0 }).is_err());
        assert!(muxer.set_extra_data(TrackId(1), Vec::new()).is_err());
        assert!(muxer.set_trim(TrackId(2), Trim::default()).is_err());
    }
}
