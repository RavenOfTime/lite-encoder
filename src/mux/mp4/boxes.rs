//! The boxes that plain and fragmented MP4 files have in common, from
//! `ftyp` down to each codec's sample entry.

use crate::codec::flac::metadata;
use crate::codec::h265::hvcc;
use crate::demux::{avcc_pixel_aspect, hvcc_pixel_aspect};
use crate::media::{Codec, Colour, PixelAspect, Rotation, Track, TrackKind};
use crate::Error;

use super::about::Naming;
use super::opus;
use super::pcm;
use super::track::{Setup, TrackWriter};
use super::vp9;

/// The movie timescale (`mvhd`, `tkhd`, `elst` durations). One tick per
/// millisecond matches the crate-wide PTS truncation convention (see
/// `media::time`).
pub(super) const MOVIE_TIMESCALE: u32 = 1000;

/// A box: its size, its name and `body`. The size is 32 bits, or 64 behind
/// the name when the box is too large for that.
pub(super) fn bx(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + body.len());
    match u32::try_from(8 + body.len()) {
        Ok(size) => {
            out.extend_from_slice(&size.to_be_bytes());
            out.extend_from_slice(fourcc);
        }
        Err(_) => {
            out.extend_from_slice(&1u32.to_be_bytes()); // the size follows
            out.extend_from_slice(fourcc);
            out.extend_from_slice(&(16 + body.len() as u64).to_be_bytes());
        }
    }
    out.extend_from_slice(body);
    out
}

/// A time or a duration: 32 bits in version 0 of a box, 64 in version 1.
fn push_time(out: &mut Vec<u8>, version: u8, value: u64) {
    if version == 0 {
        // The caller picked version 1 for anything longer.
        out.extend_from_slice(&(value as u32).to_be_bytes());
    } else {
        out.extend_from_slice(&value.to_be_bytes());
    }
}

/// The box version that holds `duration`. All ones means "not known" in
/// version 0, so that value needs version 1 too.
fn version_for(duration: u64) -> u8 {
    u8::from(duration >= u64::from(u32::MAX))
}

/// `ftyp`, with brands for what is inside.
///
/// H.264, H.265 and AAC files keep the brands they always had. AV1 asks for
/// its own brand and `iso6`, and Opus for one that knows roll groups. A
/// fragmented file needs `iso6`, the first that has everything it uses.
pub(super) fn ftyp_box<'a>(
    tracks: impl Iterator<Item = &'a TrackWriter> + Clone,
    is_fragmented: bool,
    is_quicktime: bool,
    brand: Option<[u8; 4]>,
) -> Vec<u8> {
    if is_quicktime && brand.is_none() {
        return bx(b"ftyp", b"qt  \0\0\x02\0qt  ");
    }
    let has = |codec: Codec| tracks.clone().any(|t| t.track.codec == codec);
    let mut b = Vec::new();
    let usual = if is_fragmented { b"iso6" } else { b"isom" };
    b.extend_from_slice(brand.as_ref().unwrap_or(usual)); // major_brand
    b.extend_from_slice(&0u32.to_be_bytes()); // minor_version
    // It is on the list of all brands too.
    b.extend_from_slice(brand.as_ref().map_or(&[], |brand| &brand[..]));
    b.extend_from_slice(b"isom");
    b.extend_from_slice(b"avc1");
    b.extend_from_slice(b"mp41");
    if has(Codec::Av1) || is_fragmented {
        b.extend_from_slice(b"iso6");
    } else if has(Codec::Opus) {
        b.extend_from_slice(b"iso2");
    }
    if has(Codec::Av1) {
        b.extend_from_slice(b"av01");
    }
    bx(b"ftyp", &b)
}

/// `creation` is in seconds since 1904, and 0 when it isn't known.
pub(super) fn mvhd_box(duration: u64, creation: u64, next_track_id: u32) -> Vec<u8> {
    let version = version_for(duration.max(creation));
    let mut b = vec![version, 0, 0, 0];
    push_time(&mut b, version, creation); // creation_time
    push_time(&mut b, version, 0); // modification_time
    b.extend_from_slice(&MOVIE_TIMESCALE.to_be_bytes());
    push_time(&mut b, version, duration);
    b.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    b.extend_from_slice(&0x0100u16.to_be_bytes()); // volume = 1.0
    b.extend_from_slice(&[0u8; 2]); // reserved
    b.extend_from_slice(&[0u8; 8]); // reserved
    b.extend_from_slice(&unity_matrix());
    b.extend_from_slice(&[0u8; 24]); // pre_defined
    b.extend_from_slice(&next_track_id.to_be_bytes());
    bx(b"mvhd", &b)
}

/// One entry of an edit list, at normal speed.
pub(super) struct Edit {
    /// In the movie timescale. 0 in a fragmented file means "to the end".
    pub(super) duration: u64,
    /// The track time it starts at, or -1 for an empty edit: a wait.
    pub(super) media_time: i64,
}

/// What a `trak` box says about its track besides the samples.
pub(super) struct TrakHeader {
    pub(super) id: u32,
    /// How long the track plays, in the movie timescale.
    pub(super) movie_duration: u64,
    /// The sum of its samples' durations, in the track's timescale.
    pub(super) media_duration: u64,
    pub(super) edits: Vec<Edit>,
}

/// A `trak` box for pictures or sound. `sample_entry` goes inside `stsd`, and
/// `tables` are the other boxes of `stbl`.
pub(super) fn trak_box(
    t: &TrackWriter,
    header: &TrakHeader,
    naming: &Naming,
    sample_entry: &[u8],
    tables: &[u8],
) -> Vec<u8> {
    let (handler, media_header) = if t.is_audio() {
        (b"soun", bx(b"smhd", &smhd_body()))
    } else {
        (b"vide", bx(b"vmhd", &vmhd_body()))
    };
    let kind = &t.track.kind;
    let media = Media { kind, handler, header: media_header, timescale: t.timescale, group: 0 };
    any_trak_box(&media, header, naming, sample_entry, tables)
}

/// What sort of media a track has.
pub(super) struct Media<'a> {
    pub(super) kind: &'a TrackKind,
    pub(super) handler: &'a [u8; 4],
    /// The box of `minf` that is for this sort only.
    pub(super) header: Vec<u8>,
    pub(super) timescale: u32,
    /// Of the tracks with the same number here a player shows one. 0 for none.
    pub(super) group: u16,
}

/// The same for any sort of media.
pub(super) fn any_trak_box(
    media: &Media,
    header: &TrakHeader,
    naming: &Naming,
    sample_entry: &[u8],
    tables: &[u8],
) -> Vec<u8> {
    let mut stsd = Vec::new();
    let version = u32::from(pcm::is_long_entry(sample_entry));
    stsd.extend_from_slice(&(version << 24).to_be_bytes()); // version+flags
    stsd.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    stsd.extend_from_slice(sample_entry);
    let mut stbl = bx(b"stsd", &stsd);
    stbl.extend_from_slice(tables);

    let mut minf = media.header.clone();
    minf.extend_from_slice(&bx(b"dinf", &dinf_body()));
    minf.extend_from_slice(&bx(b"stbl", &stbl));

    let mut mdia = mdhd_box(header.media_duration, media.timescale, naming.language());
    mdia.extend_from_slice(&bx(b"hdlr", &hdlr_body(media.handler)));
    mdia.extend_from_slice(&naming.long_language());
    mdia.extend_from_slice(&bx(b"minf", &minf));

    let mut trak = tkhd_box(header, media.kind, naming.is_enabled, media.group);
    if !header.edits.is_empty() {
        trak.extend_from_slice(&edts_box(&header.edits));
    }
    trak.extend_from_slice(&naming.references());
    trak.extend_from_slice(&bx(b"mdia", &mdia));
    trak.extend_from_slice(&naming.user_data());
    bx(b"trak", &trak)
}

fn edts_box(edits: &[Edit]) -> Vec<u8> {
    let needs_wide = |edit: &Edit| {
        version_for(edit.duration) == 1 || i32::try_from(edit.media_time).is_err()
    };
    let version = u8::from(edits.iter().any(needs_wide));
    let mut elst = vec![version, 0, 0, 0];
    elst.extend_from_slice(&(edits.len() as u32).to_be_bytes());
    for edit in edits {
        push_time(&mut elst, version, edit.duration); // segment_duration
        if version == 0 {
            elst.extend_from_slice(&(edit.media_time as i32).to_be_bytes());
        } else {
            elst.extend_from_slice(&edit.media_time.to_be_bytes());
        }
        elst.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate = 1.0
    }
    bx(b"edts", &bx(b"elst", &elst))
}

fn tkhd_box(header: &TrakHeader, kind: &TrackKind, is_enabled: bool, group: u16) -> Vec<u8> {
    let (width, height, rotation, volume) = match *kind {
        TrackKind::Video {
            width,
            height,
            display,
        } => (width, height, display.rotation, 0u16),
        TrackKind::Audio { .. } => (0, 0, Rotation::None, 0x0100),
    };
    let version = version_for(header.movie_duration);
    // Flags: in movie|in preview, and enabled.
    let mut b = vec![version, 0, 0, 6 | u8::from(is_enabled)];
    push_time(&mut b, version, 0); // creation_time
    push_time(&mut b, version, 0); // modification_time
    b.extend_from_slice(&header.id.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes()); // reserved
    push_time(&mut b, version, header.movie_duration);
    b.extend_from_slice(&[0u8; 8]); // reserved
    b.extend_from_slice(&0u16.to_be_bytes()); // layer
    b.extend_from_slice(&group.to_be_bytes()); // alternate_group
    b.extend_from_slice(&volume.to_be_bytes());
    b.extend_from_slice(&[0u8; 2]); // reserved
    b.extend_from_slice(&tkhd_matrix(rotation, width, height));
    b.extend_from_slice(&(width << 16).to_be_bytes()); // width, 16.16 fixed
    b.extend_from_slice(&(height << 16).to_be_bytes()); // height, 16.16 fixed
    bx(b"tkhd", &b)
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

pub(super) fn unity_matrix() -> [u8; 36] {
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // a = 1.0
    m[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // d = 1.0
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes()); // w = 1.0 (2.30 fixed)
    m
}

fn mdhd_box(duration: u64, timescale: u32, language: u16) -> Vec<u8> {
    let version = version_for(duration);
    let mut b = vec![version, 0, 0, 0];
    push_time(&mut b, version, 0); // creation_time
    push_time(&mut b, version, 0); // modification_time
    b.extend_from_slice(&timescale.to_be_bytes());
    push_time(&mut b, version, duration);
    b.extend_from_slice(&language.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    bx(b"mdhd", &b)
}

fn hdlr_body(handler: &[u8; 4]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u32.to_be_bytes()); // version+flags
    b.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    b.extend_from_slice(handler); // handler_type
    b.extend_from_slice(&[0u8; 12]); // reserved
    b.extend_from_slice(b"liteenc\0"); // name, NUL-terminated
    b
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

/// What a sample entry says about its track's samples as a whole.
#[derive(Default)]
pub(super) struct SampleSummary {
    /// Average bits per second, or 0 when it isn't known.
    pub(super) bitrate: u32,
    /// How many samples there are, and in how many milliseconds.
    pub(super) count: u64,
    pub(super) milliseconds: u64,
}

pub(super) fn sample_entry(
    t: &TrackWriter,
    summary: &SampleSummary,
    is_quicktime: bool,
) -> Result<Vec<u8>, Error> {
    match (&t.track.kind, &t.setup) {
        (TrackKind::Audio { .. }, Setup::Samples(_)) => Ok(pcm::sample_entry(&t.track, is_quicktime)),
        (
            &TrackKind::Video {
                width,
                height,
                display,
            },
            setup,
        ) => {
            let (fourcc, config): (&[u8; 4], Vec<u8>) = match setup {
                Setup::H265 { .. } => {
                    let complete = !t.has_in_band_sets;
                    let record = hvcc::set_completeness(&t.track.extra_data, complete)?;
                    (if complete { b"hvc1" } else { b"hev1" }, bx(b"hvcC", &record))
                }
                Setup::Av1 => (b"av01", bx(b"av1C", &t.track.extra_data)),
                Setup::ProRes(name) => (name, Vec::new()),
                // Before version 3 there is no setup record.
                Setup::Ffv1 if t.track.extra_data.is_empty() => (b"FFV1", Vec::new()),
                Setup::Ffv1 => (b"FFV1", bx(b"glbl", &t.track.extra_data)),
                Setup::Stills(name, _) if is_quicktime => (name, Vec::new()),
                Setup::Stills(_, object_type) => {
                    (b"mp4v", esds_box(*object_type, VISUAL, None, summary.bitrate)?)
                }
                Setup::Vp9 => {
                    let key = t
                        .vp9_key
                        .unwrap_or_else(|| vp9::KeyFrame::assumed(&t.track.extra_data));
                    let level = vp9::level(width, height, summary.count, summary.milliseconds);
                    let body =
                        vp9::vpcc_body(&key, &t.track.extra_data, level, display.colour);
                    (b"vp09", bx(b"vpcC", &body))
                }
                Setup::Carried(..) | Setup::Mpeg4 => {
                    let object_type = match setup {
                        Setup::Mpeg4 => 0x20,
                        Setup::Carried(Codec::Mpeg1Video, _) => 0x6a,
                        // MPEG-2, main profile.
                        _ => 0x61,
                    };
                    let setup = Some(&t.track.extra_data[..]).filter(|setup| !setup.is_empty());
                    let esds = esds_box(object_type, VISUAL, setup, summary.bitrate)?;
                    (b"mp4v", esds)
                }
                _ => (b"avc1", bx(b"avcC", &t.track.extra_data)),
            };
            let mut entry = Vec::new();
            entry.extend_from_slice(&[0u8; 6]); // reserved
            entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
            entry.extend_from_slice(&[0u8; 2]); // pre_defined
            entry.extend_from_slice(&[0u8; 2]); // reserved
            entry.extend_from_slice(&[0u8; 12]); // pre_defined
            // `TrackWriter::new` refuses larger pictures.
            entry.extend_from_slice(&(width as u16).to_be_bytes());
            entry.extend_from_slice(&(height as u16).to_be_bytes());
            entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horizresolution = 72 dpi
            entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vertresolution = 72 dpi
            entry.extend_from_slice(&[0u8; 4]); // reserved
            entry.extend_from_slice(&1u16.to_be_bytes()); // frame_count
            entry.extend_from_slice(&[0u8; 32]); // compressorname (empty, Pascal string)
            entry.extend_from_slice(&0x0018u16.to_be_bytes()); // depth = 24
            entry.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined = -1
            entry.extend_from_slice(&config);
            if display.colour.is_known() {
                entry.extend_from_slice(&colr_box(display.colour));
            }
            if writes_pixel_aspect(&t.track, display.pixel_aspect) {
                entry.extend_from_slice(&pasp_box(display.pixel_aspect));
            }
            Ok(bx(fourcc, &entry))
        }
        (TrackKind::Audio { .. }, Setup::Opus(config)) => {
            let mut entry = audio_entry_fields(config.coded_channels(), 16, opus::RATE);
            entry.extend_from_slice(&bx(b"dOps", &config.to_dops()));
            Ok(bx(b"Opus", &entry))
        }
        (TrackKind::Audio { .. }, Setup::Flac(info)) => {
            let bits = u16::from(info.bits_per_sample);
            let rate = flac_entry_rate(info.sample_rate);
            let mut entry = audio_entry_fields(u16::from(info.channels), bits, rate);
            // Version and flags, then the blocks without the file's marker.
            let blocks = &t.track.extra_data[metadata::MARKER.len()..];
            entry.extend_from_slice(&bx(b"dfLa", &[&[0; 4], blocks].concat()));
            Ok(bx(b"fLaC", &entry))
        }
        (TrackKind::Audio { .. }, Setup::Ac3(ac3)) => {
            let (name, box_name, record) = ac3.description();
            // Always two channels: the frames say how many there are.
            let mut entry = audio_entry_fields(2, 16, t.timescale);
            entry.extend_from_slice(&bx(box_name, &record));
            Ok(bx(name, &entry))
        }
        (&TrackKind::Audio { channels, sample_rate }, Setup::Alac(_)) => {
            let setup = &t.track.extra_data;
            let bits = u16::from(setup[5]);
            let mut entry = audio_entry_fields(u16::from(channels), bits, sample_rate);
            entry.extend_from_slice(&bx(b"alac", &[&[0; 4], &setup[..]].concat()));
            Ok(bx(b"alac", &entry))
        }
        (&TrackKind::Audio { channels, .. }, _) => {
            let mut entry = audio_entry_fields(u16::from(channels), 16, t.timescale);
            let (object_type, config) = match t.setup {
                // MPEG-2 audio is what has half the usual rates.
                Setup::MpegAudio if t.timescale < 32_000 => (0x69, None),
                Setup::MpegAudio => (0x6b, None),
                Setup::Carried(..) => (DTS, None),
                _ => (0x40, Some(&t.track.extra_data[..])),
            };
            entry.extend_from_slice(&esds_box(object_type, AUDIO, config, summary.bitrate)?);
            Ok(bx(b"mp4a", &entry))
        }
    }
}

/// The rate a `fLaC` sample entry states. One that doesn't fit in 16 bits is
/// halved until it does, as long as nothing is lost, and is 65535 otherwise.
/// STREAMINFO has the real one.
fn flac_entry_rate(rate: u32) -> u32 {
    let mut fitting = rate;
    while fitting > 0xFFFF {
        if !fitting.is_multiple_of(2) {
            return 0xFFFF;
        }
        fitting /= 2;
    }
    fitting
}

/// The fixed fields of an audio sample entry.
pub(super) fn audio_entry_fields(channels: u16, bits: u16, rate: u32) -> Vec<u8> {
    // 16.16 fixed; a rate that doesn't fit is written as 0.
    let rate_fixed = if rate > 0xFFFF { 0 } else { rate << 16 };
    let mut entry = Vec::new();
    entry.extend_from_slice(&[0u8; 6]); // reserved
    entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    entry.extend_from_slice(&[0u8; 8]); // reserved
    entry.extend_from_slice(&channels.to_be_bytes());
    entry.extend_from_slice(&bits.to_be_bytes()); // sample size
    entry.extend_from_slice(&[0u8; 4]); // reserved
    entry.extend_from_slice(&rate_fixed.to_be_bytes());
    entry
}

/// Stream types: ISO/IEC 14496-1, table 6.
const VISUAL: u8 = 4;
const AUDIO: u8 = 5;

/// The object type that was registered for DTS.
const DTS: u8 = 0xa9;

/// `object_type` is 0x40 for MPEG-4 audio, which has a setup record, 0x6b for
/// MPEG-1 and 0x69 for MPEG-2 audio.
fn esds_box(
    object_type: u8,
    stream_type: u8,
    config: Option<&[u8]>,
    bitrate: u32,
) -> Result<Vec<u8>, Error> {
    let mut tag4 = Vec::new();
    tag4.push(object_type);
    tag4.push(stream_type << 2 | 1); // the lowest bit is always set
    tag4.extend_from_slice(&[0u8; 3]); // bufferSizeDB
    tag4.extend_from_slice(&bitrate.to_be_bytes()); // maxBitrate
    tag4.extend_from_slice(&bitrate.to_be_bytes()); // averageBitrate
    if let Some(config) = config {
        push_descriptor(&mut tag4, 0x05, config)?;
    }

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

/// The two boxes that say how many Opus packets before a random access point
/// must be decoded first: the distance in `sgpd`, and in `sbgp` that it holds
/// for all `count` samples. `description` is which entry of `sgpd` that is.
pub(super) fn roll_group_boxes(distance: u16, count: u32, description: u32) -> [Vec<u8>; 2] {
    let mut sgpd = vec![1, 0, 0, 0]; // version 1
    sgpd.extend_from_slice(b"roll");
    sgpd.extend_from_slice(&2u32.to_be_bytes()); // default_length
    sgpd.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    // Counted backwards. `roll_packets` gives 32 at most.
    sgpd.extend_from_slice(&(-(distance as i16)).to_be_bytes());

    let mut sbgp = vec![0; 4]; // version+flags
    sbgp.extend_from_slice(b"roll");
    if count == 0 {
        sbgp.extend_from_slice(&0u32.to_be_bytes()); // entry_count
    } else {
        sbgp.extend_from_slice(&1u32.to_be_bytes()); // entry_count
        sbgp.extend_from_slice(&count.to_be_bytes());
        sbgp.extend_from_slice(&description.to_be_bytes());
    }
    [bx(b"sgpd", &sgpd), bx(b"sbgp", &sbgp)]
}
