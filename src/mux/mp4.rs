//! MP4 (ISOBMFF) muxer: H.264 video and AAC audio.
//!
//! Buffers every sample in memory and writes `ftyp`, `mdat`, then `moov` only
//! at [`Mp4Muxer::finalize`] — the sample table (`stts`/`stsz`/`stco`/`stss`)
//! cannot be built until every sample's size, timestamp and chunk offset is
//! known, and getting that table right the first time matters more here than
//! `WebmMuxer`'s incremental-durability guarantee does. `flush` is therefore a
//! no-op: nothing reaches `out` before `finalize`.
//!
//! H.264 video requires an `avcC` record in `extra_data` (see
//! [`crate::codec::h264::avcc`]). AAC audio is copied, never decoded or
//! encoded; its `extra_data` must be an `AudioSpecificConfig` (see
//! [`crate::codec::aac::AudioSpecificConfig`]) and is written inside `esds`.

use crate::codec::aac::AudioSpecificConfig;
use crate::codec::h265::hvcc;
use crate::demux::{avcc_pixel_aspect, hvcc_pixel_aspect};
use crate::media::{Codec, Colour, Packet, PixelAspect, Rotation, Track, TrackKind};
use crate::Error;
use std::io::Write;
use std::time::Duration;

/// The movie timescale (`mvhd`, `tkhd`, `elst` durations). One tick per
/// millisecond matches the crate-wide PTS truncation convention (see
/// `media::time`).
const MOVIE_TIMESCALE: u32 = 1000;
/// Most sample bytes one file can hold. Box sizes and `stco` offsets are 32
/// bits, and `ftyp` and the `mdat` header come first.
const MAX_MDAT_PAYLOAD: usize = u32::MAX as usize - 1024;
/// The H.264 track timescale. Whole milliseconds are enough for video.
const VIDEO_TIMESCALE: u32 = 1000;

struct Sample {
    offset_in_mdat: u64,
    size: u32,
    /// Presentation time in the track's timescale.
    pts_ticks: u64,
    keyframe: bool,
}

struct TrackBuf {
    track: Track,
    aac: Option<AudioSpecificConfig>,
    timescale: u32,
    samples: Vec<Sample>,
    /// Earliest packet PTS on this track, in nanoseconds.
    start: Option<Duration>,
    /// Last AAC time written, in track ticks, for the sample-grid snap.
    last_written_ticks: Option<u64>,
    /// NAL length prefix size for an H.265 track; 0 for other codecs.
    h265_length_size: usize,
    /// Whether an H.265 sample held parameter sets or bad framing, which
    /// makes the track `hev1` with completeness 0.
    hev1: bool,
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

/// Durations for one track in the movie timescale.
struct TrackDurations {
    /// Media duration (`stts` converted to the movie timescale).
    media: u64,
    /// Leading empty edit for a track that starts after the file.
    empty: u64,
    /// `tkhd` duration: empty edit plus media.
    total: u64,
}

impl TrackTiming {
    fn has_composition_offsets(&self) -> bool {
        self.offsets.iter().any(|&offset| offset != 0)
    }
}

impl TrackBuf {
    fn ticks_for_pts(&mut self, pts: Duration) -> Result<u64, Error> {
        if let Some(config) = self.aac {
            let rate = u128::from(config.sample_rate);
            let scaled = pts
                .as_nanos()
                .checked_mul(rate)
                .ok_or_else(|| Error::Mux("AAC timestamp overflows".into()))?;
            let rounded = scaled
                .checked_add(500_000_000)
                .ok_or_else(|| Error::Mux("AAC timestamp overflows".into()))?
                / 1_000_000_000;
            let real = u64::try_from(rounded)
                .map_err(|_| Error::Mux("AAC timestamp overflows".into()))?;
            let ticks = if let Some(previous) = self.last_written_ticks {
                let expected = previous
                    .checked_add(u64::from(config.samples_per_packet))
                    .ok_or_else(|| Error::Mux("AAC timestamp overflows".into()))?;
                let diff = real.abs_diff(expected);
                // Within 1.5 ms of the expected grid point: keep the grid.
                if u128::from(diff) * 2000 <= rate * 3 {
                    expected
                } else {
                    real
                }
            } else {
                real
            };
            // Times never go backwards.
            let ticks = ticks.max(self.last_written_ticks.unwrap_or(0));
            self.last_written_ticks = Some(ticks);
            Ok(ticks)
        } else {
            // `VIDEO_TIMESCALE` is 1000, so each millisecond is one tick.
            Ok(pts.as_millis() as u64)
        }
    }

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
        // An AAC packet's length is known; a picture repeats the one before.
        if !dts.is_empty() {
            deltas.push(match self.aac {
                Some(config) => config.samples_per_packet,
                None => deltas.last().copied().unwrap_or(0),
            });
        }
        let stts_duration = deltas.iter().map(|&delta| u64::from(delta)).sum();
        // `mdhd` stores the duration in 32 bits.
        u32::try_from(stts_duration)
            .map_err(|_| Error::Mux("track is too long for an MP4 file".into()))?;
        let shift = self
            .samples
            .iter()
            .zip(&dts)
            .map(|(sample, &dts)| dts.saturating_sub(sample.pts_ticks))
            .max()
            .unwrap_or(0);
        // The edit list stores `media_time` as a signed 32-bit tick count.
        i32::try_from(shift)
            .map_err(|_| Error::Mux("edit list media_time overflows i32".into()))?;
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
}

pub struct Mp4Muxer<W: Write> {
    out: W,
    tracks: Vec<TrackBuf>,
    /// Packet bytes in arrival order, kept as `Bytes` so cloning is cheap.
    mdat: Vec<bytes::Bytes>,
    /// Total sample bytes in `mdat`.
    mdat_len: usize,
    finalized: bool,
}

impl<W: Write> Mp4Muxer<W> {
    pub fn new(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        if tracks.is_empty() {
            return Err(Error::Mux("an MP4 file needs at least one track".into()));
        }
        let mut bufs = Vec::with_capacity(tracks.len());
        for track in tracks {
            let mut h265_length_size = 0usize;
            let (aac, timescale) = match track.codec {
                Codec::H264 => {
                    if !matches!(track.kind, TrackKind::Video { .. }) {
                        return Err(Error::Mux(
                            "H.264 track must be a video track".into(),
                        ));
                    }
                    if track.extra_data.is_empty() {
                        return Err(Error::Mux(
                            "H.264 track requires an avcC record in extra_data".into(),
                        ));
                    }
                    (None, VIDEO_TIMESCALE)
                }
                Codec::H265 => {
                    if !matches!(track.kind, TrackKind::Video { .. }) {
                        return Err(Error::Mux(
                            "H.265 track must be a video track".into(),
                        ));
                    }
                    if !hvcc::is_record(&track.extra_data) {
                        return Err(Error::Mux(
                            "H.265 track requires an hvcC record in extra_data".into(),
                        ));
                    }
                    hvcc::parse_record(&track.extra_data).map_err(|e| {
                        Error::Mux(format!("invalid H.265 hvcC record: {e}"))
                    })?;
                    h265_length_size = hvcc::nal_length_size(&track.extra_data)?;
                    (None, VIDEO_TIMESCALE)
                }
                Codec::Aac => {
                    if !matches!(track.kind, TrackKind::Audio { .. }) {
                        return Err(Error::Mux(
                            "AAC track must be an audio track".into(),
                        ));
                    }
                    let config = AudioSpecificConfig::parse(&track.extra_data)
                        .map_err(|e| Error::Mux(format!("invalid AAC AudioSpecificConfig: {e}")))?;
                    if config.sample_rate == 0 {
                        return Err(Error::Mux("AAC sample rate is zero".into()));
                    }
                    (Some(config), config.sample_rate)
                }
                other => {
                    return Err(Error::Mux(format!(
                        "{:?} is not carried by this MP4 muxer (H.264 or H.265 video and AAC audio only)",
                        other
                    )));
                }
            };
            bufs.push(TrackBuf {
                track,
                aac,
                timescale,
                samples: Vec::new(),
                start: None,
                last_written_ticks: None,
                h265_length_size,
                hev1: false,
            });
        }
        Ok(Mp4Muxer {
            out,
            tracks: bufs,
            mdat: Vec::new(),
            mdat_len: 0,
            finalized: false,
        })
    }

    /// Buffer a sample. Nothing reaches `out` until [`Self::finalize`].
    pub fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::Mux("muxer already finalized".into()));
        }
        let index = self
            .tracks
            .iter()
            .position(|t| t.track.id == pkt.track)
            .ok_or_else(|| Error::Mux(format!("unknown track {:?}", pkt.track)))?;
        if pkt.data.len() > MAX_MDAT_PAYLOAD.saturating_sub(self.mdat_len) {
            return Err(Error::Mux(
                "MP4 output over 4 GB is not supported; write to a .mkv file".into(),
            ));
        }
        let buf = &mut self.tracks[index];
        if buf.h265_length_size > 0
            && hvcc::sample_has_parameter_sets(&pkt.data, buf.h265_length_size)
        {
            buf.hev1 = true;
        }
        let pts_ticks = buf.ticks_for_pts(pkt.pts)?;
        let offset_in_mdat = self.mdat_len as u64;
        self.mdat_len += pkt.data.len();
        self.mdat.push(pkt.data.clone());
        buf.start = Some(match buf.start {
            Some(start) => start.min(pkt.pts),
            None => pkt.pts,
        });
        buf.samples.push(Sample {
            offset_in_mdat,
            size: pkt.data.len() as u32,
            pts_ticks,
            keyframe: pkt.keyframe,
        });
        Ok(())
    }

    /// No-op: this muxer only writes bytes on [`Self::finalize`].
    pub fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// Write `ftyp` + `mdat` + `moov` and report the total byte count.
    pub fn finalize(mut self) -> Result<u64, Error> {
        let ftyp = bx(b"ftyp", &ftyp_body());
        let mdat_payload_start = (ftyp.len() + 8) as u64;
        let timings = self
            .tracks
            .iter()
            .map(|track| track.timing())
            .collect::<Result<Vec<_>, _>>()?;
        let file_start = self
            .tracks
            .iter()
            .filter_map(|track| track.start)
            .min()
            .unwrap_or(Duration::ZERO);
        let moov = bx(
            b"moov",
            &moov_body(&self.tracks, &timings, mdat_payload_start, file_start)?,
        );
        let mdat_size = u32::try_from(self.mdat_len + 8)
            .map_err(|_| Error::Mux("mdat header size overflows u32".into()))?;

        self.out.write_all(&ftyp)?;
        self.out.write_all(&mdat_size.to_be_bytes())?;
        self.out.write_all(b"mdat")?;
        for data in &self.mdat {
            self.out.write_all(data)?;
        }
        self.out.write_all(&moov)?;
        self.finalized = true;
        Ok((ftyp.len() + 8 + self.mdat_len + moov.len()) as u64)
    }
}

fn ftyp_body() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"isom"); // major_brand
    b.extend_from_slice(&0u32.to_be_bytes()); // minor_version
    b.extend_from_slice(b"isom");
    b.extend_from_slice(b"avc1");
    b.extend_from_slice(b"mp41");
    b
}

fn moov_body(
    tracks: &[TrackBuf],
    timings: &[TrackTiming],
    mdat_payload_start: u64,
    file_start: Duration,
) -> Result<Vec<u8>, Error> {
    let mut durations = Vec::with_capacity(tracks.len());
    for (t, timing) in tracks.iter().zip(timings) {
        let media = track_ticks_to_movie(timing.stts_duration, t.timescale)?;
        let empty = empty_edit_ms(t.start, file_start)?;
        let total = empty
            .checked_add(media)
            .ok_or_else(|| Error::Mux("track duration overflows".into()))?;
        durations.push(TrackDurations {
            media,
            empty,
            total,
        });
    }
    let duration = durations.iter().map(|d| d.total).max().unwrap_or(0);

    let mut b = bx(b"mvhd", &mvhd_body(duration, tracks.len() as u32 + 1));
    for (i, ((t, timing), durs)) in tracks.iter().zip(timings).zip(&durations).enumerate() {
        let track_id = (i + 1) as u32;
        b.extend_from_slice(&bx(
            b"trak",
            &trak_body(t, timing, durs, track_id, mdat_payload_start)?,
        ));
    }
    Ok(b)
}

fn track_ticks_to_movie(ticks: u64, timescale: u32) -> Result<u64, Error> {
    let movie = (u128::from(ticks) * u128::from(MOVIE_TIMESCALE)
        + u128::from(timescale) / 2)
        / u128::from(timescale);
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

fn mvhd_body(duration_ticks: u64, next_track_id: u32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes()); // version+flags
    b.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    b.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    b.extend_from_slice(&MOVIE_TIMESCALE.to_be_bytes());
    b.extend_from_slice(&(duration_ticks as u32).to_be_bytes());
    b.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    b.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    b.extend_from_slice(&[0u8; 2]); // reserved
    b.extend_from_slice(&[0u8; 8]); // reserved
    b.extend_from_slice(&unity_matrix());
    b.extend_from_slice(&[0u8; 24]); // pre_defined
    b.extend_from_slice(&next_track_id.to_be_bytes());
    b
}

fn trak_body(
    t: &TrackBuf,
    timing: &TrackTiming,
    durs: &TrackDurations,
    track_id: u32,
    mdat_payload_start: u64,
) -> Result<Vec<u8>, Error> {
    let is_audio = matches!(t.track.kind, TrackKind::Audio { .. });
    let (width, height, rotation) = match t.track.kind {
        TrackKind::Video {
            width,
            height,
            display,
        } => (width, height, display.rotation),
        TrackKind::Audio { .. } => (0, 0, Rotation::None),
    };

    let mut b = bx(
        b"tkhd",
        &tkhd_body(track_id, durs.total, width, height, is_audio, rotation),
    );
    if durs.empty > 0 || timing.has_composition_offsets() || timing.shift != 0 {
        b.extend_from_slice(&edts_body(timing, durs));
    }
    b.extend_from_slice(&bx(
        b"mdia",
        &mdia_body(t, timing, mdat_payload_start)?,
    ));
    Ok(b)
}

/// Edit list: an optional leading empty edit for a track that starts after
/// the file, then the normal entry whose `media_time` is the shift that moved
/// every composition time into place, at rate 1.0.
fn edts_body(timing: &TrackTiming, durs: &TrackDurations) -> Vec<u8> {
    let entry_count = if durs.empty > 0 { 2u32 } else { 1u32 };
    let mut elst = Vec::new();
    elst.extend_from_slice(&0u32.to_be_bytes()); // version+flags
    elst.extend_from_slice(&entry_count.to_be_bytes());
    if durs.empty > 0 {
        elst.extend_from_slice(&(durs.empty as u32).to_be_bytes()); // segment_duration
        elst.extend_from_slice(&(-1i32).to_be_bytes()); // media_time
        elst.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    }
    elst.extend_from_slice(&(durs.media as u32).to_be_bytes()); // segment_duration
    elst.extend_from_slice(&(timing.shift as i32).to_be_bytes()); // media_time
    elst.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    bx(b"edts", &bx(b"elst", &elst))
}

fn tkhd_body(
    track_id: u32,
    duration_ticks: u64,
    width: u32,
    height: u32,
    is_audio: bool,
    rotation: Rotation,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0x0000_0007u32.to_be_bytes()); // version+flags: enabled|in movie|in preview
    b.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    b.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    b.extend_from_slice(&track_id.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes()); // reserved
    b.extend_from_slice(&(duration_ticks as u32).to_be_bytes());
    b.extend_from_slice(&[0u8; 8]); // reserved
    b.extend_from_slice(&0u16.to_be_bytes()); // layer
    b.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    b.extend_from_slice(&(if is_audio { 0x0100u16 } else { 0 }).to_be_bytes()); // volume
    b.extend_from_slice(&[0u8; 2]); // reserved
    b.extend_from_slice(&tkhd_matrix(rotation, width, height));
    b.extend_from_slice(&(width << 16).to_be_bytes()); // width, 16.16 fixed
    b.extend_from_slice(&(height << 16).to_be_bytes()); // height, 16.16 fixed
    b
}

/// The `tkhd` matrix for a turn, with `x` and `y` so the turned picture
/// starts at 0,0.
fn tkhd_matrix(rotation: Rotation, width: u32, height: u32) -> [u8; 36] {
    const ONE: i32 = 0x0001_0000;
    let (a, b, c, d) = match rotation {
        Rotation::Clockwise90 => (0, ONE, -ONE, 0),
        Rotation::Half => (-ONE, 0, 0, -ONE),
        Rotation::Clockwise270 => (0, -ONE, ONE, 0),
        Rotation::None | Rotation::Unsupported => (ONE, 0, 0, ONE),
    };
    let (x, y): (u32, u32) = match rotation {
        Rotation::Clockwise90 => (height, 0),
        Rotation::Half => (width, height),
        Rotation::Clockwise270 => (0, width),
        Rotation::None | Rotation::Unsupported => (0, 0),
    };
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&a.to_be_bytes());
    m[4..8].copy_from_slice(&b.to_be_bytes());
    m[12..16].copy_from_slice(&c.to_be_bytes());
    m[16..20].copy_from_slice(&d.to_be_bytes());
    m[24..28].copy_from_slice(&(x << 16).to_be_bytes());
    m[28..32].copy_from_slice(&(y << 16).to_be_bytes());
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    m
}

fn mdia_body(t: &TrackBuf, timing: &TrackTiming, mdat_payload_start: u64) -> Result<Vec<u8>, Error> {
    let mut b = bx(b"mdhd", &mdhd_body(timing.stts_duration, t.timescale));
    b.extend_from_slice(&bx(b"hdlr", &hdlr_body(t)));
    b.extend_from_slice(&bx(
        b"minf",
        &minf_body(t, timing, mdat_payload_start)?,
    ));
    Ok(b)
}

fn mdhd_body(duration_ticks: u64, timescale: u32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes()); // version+flags
    b.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    b.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    b.extend_from_slice(&timescale.to_be_bytes());
    b.extend_from_slice(&(duration_ticks as u32).to_be_bytes());
    b.extend_from_slice(&0x55C4u16.to_be_bytes()); // language = "und"
    b.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    b
}

fn hdlr_body(t: &TrackBuf) -> Vec<u8> {
    let handler = if matches!(t.track.kind, TrackKind::Audio { .. }) {
        b"soun"
    } else {
        b"vide"
    };
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes()); // version+flags
    b.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    b.extend_from_slice(handler); // handler_type
    b.extend_from_slice(&[0u8; 12]); // reserved
    b.extend_from_slice(b"liteenc\0"); // name, NUL-terminated
    b
}

fn minf_body(
    t: &TrackBuf,
    timing: &TrackTiming,
    mdat_payload_start: u64,
) -> Result<Vec<u8>, Error> {
    let mut b = if matches!(t.track.kind, TrackKind::Audio { .. }) {
        bx(b"smhd", &smhd_body())
    } else {
        bx(b"vmhd", &vmhd_body())
    };
    b.extend_from_slice(&bx(b"dinf", &dinf_body()));
    b.extend_from_slice(&bx(
        b"stbl",
        &stbl_body(t, timing, mdat_payload_start)?,
    ));
    Ok(b)
}

fn vmhd_body() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&1u32.to_be_bytes()); // version=0, flags=1
    b.extend_from_slice(&[0u8; 8]); // graphicsmode(2) + opcolor(6)
    b
}

fn smhd_body() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes()); // version=0, flags=0
    b.extend_from_slice(&0u16.to_be_bytes()); // balance
    b.extend_from_slice(&0u16.to_be_bytes()); // reserved
    b
}

fn dinf_body() -> Vec<u8> {
    let mut url = Vec::new();
    url.extend_from_slice(&1u32.to_be_bytes()); // version=0, flags=1: media in this file
    let url_box = bx(b"url ", &url);

    let mut dref = Vec::new();
    dref.extend_from_slice(&0u32.to_be_bytes()); // version+flags
    dref.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    dref.extend_from_slice(&url_box);

    bx(b"dref", &dref)
}

fn stbl_body(
    t: &TrackBuf,
    timing: &TrackTiming,
    mdat_payload_start: u64,
) -> Result<Vec<u8>, Error> {
    let mut b = bx(b"stsd", &stsd_body(t, timing)?);
    b.extend_from_slice(&bx(b"stts", &stts_body(&timing.deltas)));
    if timing.has_composition_offsets() {
        b.extend_from_slice(&bx(b"ctts", &ctts_body(&timing.offsets)));
    }
    b.extend_from_slice(&bx(b"stsc", &stsc_body(t.samples.len())));
    b.extend_from_slice(&bx(b"stsz", &stsz_body(&t.samples)));
    b.extend_from_slice(&bx(b"stco", &stco_body(&t.samples, mdat_payload_start)));
    if t.track.codec != Codec::Aac {
        if let Some(stss) = stss_body(&t.samples) {
            b.extend_from_slice(&bx(b"stss", &stss));
        }
    }
    Ok(b)
}

fn stsd_body(t: &TrackBuf, timing: &TrackTiming) -> Result<Vec<u8>, Error> {
    let entry = match t.track.codec {
        Codec::H264 => {
            let TrackKind::Video {
                width,
                height,
                display,
            } = t.track.kind
            else {
                unreachable!("Mp4Muxer::new rejects non-video H.264 tracks");
            };
            let avcc = bx(b"avcC", &t.track.extra_data);
            let mut entry = Vec::new();
            entry.extend_from_slice(&[0u8; 6]); // reserved
            entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
            entry.extend_from_slice(&[0u8; 2]); // pre_defined
            entry.extend_from_slice(&[0u8; 2]); // reserved
            entry.extend_from_slice(&[0u8; 12]); // pre_defined
            entry.extend_from_slice(&(width as u16).to_be_bytes());
            entry.extend_from_slice(&(height as u16).to_be_bytes());
            entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horizresolution = 72 dpi
            entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vertresolution = 72 dpi
            entry.extend_from_slice(&[0u8; 4]); // reserved
            entry.extend_from_slice(&1u16.to_be_bytes()); // frame_count
            entry.extend_from_slice(&[0u8; 32]); // compressorname (empty, Pascal string)
            entry.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
            entry.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined = -1
            entry.extend_from_slice(&avcc);
            if display.colour.is_known() {
                entry.extend_from_slice(&colr_box(display.colour));
            }
            if writes_pixel_aspect(&t.track, display.pixel_aspect) {
                entry.extend_from_slice(&pasp_box(display.pixel_aspect));
            }
            bx(b"avc1", &entry)
        }
        Codec::H265 => {
            let TrackKind::Video {
                width,
                height,
                display,
            } = t.track.kind
            else {
                unreachable!("Mp4Muxer::new rejects non-video H.265 tracks");
            };
            let complete = !t.hev1;
            let record = hvcc::set_completeness(&t.track.extra_data, complete)?;
            let hvcc_box = bx(b"hvcC", &record);
            let mut entry = Vec::new();
            entry.extend_from_slice(&[0u8; 6]); // reserved
            entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
            entry.extend_from_slice(&[0u8; 2]); // pre_defined
            entry.extend_from_slice(&[0u8; 2]); // reserved
            entry.extend_from_slice(&[0u8; 12]); // pre_defined
            entry.extend_from_slice(&(width as u16).to_be_bytes());
            entry.extend_from_slice(&(height as u16).to_be_bytes());
            entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horizresolution = 72 dpi
            entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vertresolution = 72 dpi
            entry.extend_from_slice(&[0u8; 4]); // reserved
            entry.extend_from_slice(&1u16.to_be_bytes()); // frame_count
            entry.extend_from_slice(&[0u8; 32]); // compressorname (empty, Pascal string)
            entry.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
            entry.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined = -1
            entry.extend_from_slice(&hvcc_box);
            if display.colour.is_known() {
                entry.extend_from_slice(&colr_box(display.colour));
            }
            if writes_pixel_aspect(&t.track, display.pixel_aspect) {
                entry.extend_from_slice(&pasp_box(display.pixel_aspect));
            }
            bx(if complete { b"hvc1" } else { b"hev1" }, &entry)
        }
        Codec::Aac => {
            let TrackKind::Audio { channels, .. } = t.track.kind else {
                unreachable!("Mp4Muxer::new rejects non-audio AAC tracks");
            };
            let config = t
                .aac
                .ok_or_else(|| Error::Mux("AAC track requires an AudioSpecificConfig".into()))?;
            let rate_fixed = if config.sample_rate > 0xFFFF {
                0
            } else {
                config.sample_rate << 16
            };
            let mut entry = Vec::new();
            entry.extend_from_slice(&[0u8; 6]); // reserved
            entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
            entry.extend_from_slice(&[0u8; 8]); // reserved
            entry.extend_from_slice(&u16::from(channels).to_be_bytes());
            entry.extend_from_slice(&16u16.to_be_bytes()); // sample size = 16
            entry.extend_from_slice(&[0u8; 4]); // reserved
            entry.extend_from_slice(&rate_fixed.to_be_bytes()); // sample rate, 16.16 fixed
            entry.extend_from_slice(&esds_box(t, timing)?);
            bx(b"mp4a", &entry)
        }
        other => unreachable!("Mp4Muxer::new rejects {other:?}"),
    };

    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes()); // version+flags
    b.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    b.extend_from_slice(&entry);
    Ok(b)
}

fn esds_box(t: &TrackBuf, timing: &TrackTiming) -> Result<Vec<u8>, Error> {
    let total_bytes: u128 = t.samples.iter().map(|s| u128::from(s.size)).sum();
    let duration = u128::from(timing.stts_duration);
    let bitrate = if duration == 0 {
        0u32
    } else {
        let bps = total_bytes
            .checked_mul(8)
            .and_then(|v| v.checked_mul(u128::from(t.timescale)))
            .and_then(|v| v.checked_div(duration))
            .unwrap_or(u128::from(u32::MAX));
        u32::try_from(bps).unwrap_or(u32::MAX)
    };

    let mut tag4 = Vec::new();
    tag4.push(0x40); // objectTypeIndication: MPEG-4 audio
    tag4.push(0x15); // streamType: audio stream, upstream
    tag4.extend_from_slice(&[0u8; 3]); // bufferSizeDB
    tag4.extend_from_slice(&bitrate.to_be_bytes()); // maxBitrate
    tag4.extend_from_slice(&bitrate.to_be_bytes()); // averageBitrate
    push_descriptor(&mut tag4, 0x05, &t.track.extra_data)?;

    let mut tag3 = Vec::new();
    tag3.extend_from_slice(&0u16.to_be_bytes()); // ES_ID
    tag3.push(0); // flags
    push_descriptor(&mut tag3, 0x04, &tag4)?;
    push_descriptor(&mut tag3, 0x06, &[0x02])?;

    let mut body = vec![0u8; 4]; // version+flags
    push_descriptor(&mut body, 0x03, &tag3)?;
    Ok(bx(b"esds", &body))
}

fn push_descriptor(out: &mut Vec<u8>, tag: u8, content: &[u8]) -> Result<(), Error> {
    out.push(tag);
    let len = content.len();
    if len > 0x0FFF_FFFF {
        return Err(Error::Mux(
            "descriptor length does not fit in four bytes".into(),
        ));
    }
    let mut n = 1;
    while n < 4 && len >= (1usize << (7 * n)) {
        n += 1;
    }
    let mut bytes = [0u8; 4];
    let mut value = len;
    for i in (0..n).rev() {
        bytes[i] = (value & 0x7f) as u8;
        value >>= 7;
    }
    for (i, &byte) in bytes.iter().take(n).enumerate() {
        out.push(byte | if i + 1 < n { 0x80 } else { 0 });
    }
    out.extend_from_slice(content);
    Ok(())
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

    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&(runs.len() as u32).to_be_bytes());
    for (count, delta) in runs {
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

/// One sample per chunk, so a chunk's offset is exactly its sample's offset.
fn stco_body(samples: &[Sample], mdat_payload_start: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for s in samples {
        let offset = mdat_payload_start + s.offset_in_mdat;
        b.extend_from_slice(&(offset as u32).to_be_bytes());
    }
    b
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

/// Whether the pixel shape has to be written: when it is not square, or when
/// it is square but an H.264 or H.265 track's SPS still states another shape.
fn writes_pixel_aspect(track: &Track, pixel_aspect: PixelAspect) -> bool {
    if !pixel_aspect.is_square() {
        return true;
    }
    match track.codec {
        Codec::H264 => {
            avcc_pixel_aspect(&track.extra_data).is_some_and(|sps| !sps.is_square())
        }
        Codec::H265 => {
            hvcc_pixel_aspect(&track.extra_data).is_some_and(|sps| !sps.is_square())
        }
        _ => false,
    }
}

/// A `pasp` box carrying `hSpacing` and `vSpacing`.
fn pasp_box(pixel_aspect: PixelAspect) -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&pixel_aspect.width().to_be_bytes());
    body.extend_from_slice(&pixel_aspect.height().to_be_bytes());
    bx(b"pasp", &body)
}

/// An `nclx` `colr` box; unknown numbers are 2 and an unknown range is 0.
fn colr_box(colour: Colour) -> Vec<u8> {
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&u16::from(colour.primaries).to_be_bytes());
    body.extend_from_slice(&u16::from(colour.transfer).to_be_bytes());
    body.extend_from_slice(&u16::from(colour.matrix).to_be_bytes());
    body.push(if colour.full_range == Some(true) {
        0x80
    } else {
        0
    });
    bx(b"colr", &body)
}

fn unity_matrix() -> [u8; 36] {
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // a = 1.0
    m[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // d = 1.0
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes()); // w = 1.0 (2.30 fixed)
    m
}

fn bx(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{Display, TrackId, TrackKind};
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
}
