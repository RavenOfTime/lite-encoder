//! Shared Matroska container writer behind [`super::WebmMuxer`] and
//! [`super::MkvMuxer`].
//!
//! WebM is a restricted Matroska profile: identical element structure, a
//! narrower codec list, and a `"webm"` DocType instead of `"matroska"`. The
//! two muxers differ only in those two things, so the cluster-batching core
//! — the part worth getting right once — lives here.
//!
//! Written for recording rather than for file conversion, so the priorities
//! are: the file on disk is always playable, and a crash costs at most one
//! cluster. The Segment is left unknown-sized while open and clusters are
//! buffered then written whole, so a truncated file stays valid up to its
//! last complete cluster.

use super::ebml::{self, id};
use crate::demux::{avcc_pixel_aspect, hvcc_pixel_aspect};
use crate::media::time::{self, webm_block_offset, webm_ticks, MAX_CLUSTER_SPAN};
use crate::audio::{decoded_rate, frames_to_time};
use crate::codec::mp3::{FrameHeader, Layer};
use crate::media::{Codec, Colour, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind};
use crate::Error;
use std::io::Write;
use std::time::Duration;

/// Nanoseconds of padding at the end of what a block decodes to. A signed
/// child of `BlockGroup`.
pub(crate) const DISCARD_PADDING: u32 = 0x75A2;
/// Nanoseconds a decoder needs to hear before its output is right.
const SEEK_PRE_ROLL: u32 = 0x56BB;

pub(super) struct MatroskaMuxer<W: Write> {
    out: W,
    tracks: Vec<Track>,
    cluster: Vec<u8>,
    cluster_base: Option<Duration>,
    bytes_written: u64,
    last_pts: Duration,
    finalized: bool,
}

impl<W: Write> MatroskaMuxer<W> {
    /// Write the EBML header and track headers.
    ///
    /// `accept` rejects any track this muxer's flavour cannot legally carry,
    /// so an invalid file is never created in the first place.
    ///
    /// `delays` says which sound tracks start with samples that are not meant
    /// to be heard, and with how many. The others get no `CodecDelay`.
    pub(super) fn new(
        mut out: W,
        tracks: Vec<Track>,
        delays: Vec<(TrackId, u32)>,
        doctype: &str,
        accept: &dyn Fn(Codec) -> bool,
    ) -> Result<Self, Error> {
        if tracks.is_empty() {
            return Err(Error::Mux(
                "a Matroska file needs at least one track".into(),
            ));
        }

        let mut head = Vec::new();
        Self::write_ebml_header(&mut head, doctype, &tracks, &delays);
        ebml::write_id(&mut head, id::SEGMENT);
        head.extend_from_slice(&ebml::UNKNOWN_SIZE);
        Self::write_info(&mut head);
        Self::write_tracks(&mut head, &tracks, &delays, accept, doctype == "webm")?;

        out.write_all(&head)?;
        let bytes_written = head.len() as u64;

        Ok(MatroskaMuxer {
            out,
            tracks,
            cluster: Vec::with_capacity(256 * 1024),
            cluster_base: None,
            bytes_written,
            last_pts: Duration::ZERO,
            finalized: false,
        })
    }

    fn write_ebml_header(
        out: &mut Vec<u8>,
        doctype: &str,
        tracks: &[Track],
        delays: &[(TrackId, u32)],
    ) {
        // `Colour`, `Projection`, `CodecDelay` and `DiscardPadding` came with
        // version 4 of the format.
        let needs_v4 = tracks.iter().any(|t| match t.kind {
            TrackKind::Video { display, .. } => {
                display.colour.is_known() || is_turn(display.rotation)
            }
            TrackKind::Audio { .. } => delay_of(delays, t.id).is_some(),
        });
        let mut b = Vec::new();
        ebml::write_uint(&mut b, id::EBML_VERSION, 1);
        ebml::write_uint(&mut b, id::EBML_READ_VERSION, 1);
        ebml::write_uint(&mut b, id::EBML_MAX_ID_LENGTH, 4);
        ebml::write_uint(&mut b, id::EBML_MAX_SIZE_LENGTH, 8);
        ebml::write_string(&mut b, id::DOC_TYPE, doctype);
        ebml::write_uint(&mut b, id::DOC_TYPE_VERSION, if needs_v4 { 4 } else { 2 });
        ebml::write_uint(&mut b, id::DOC_TYPE_READ_VERSION, 2);
        ebml::write_master(out, id::EBML, &b);
    }

    fn write_info(out: &mut Vec<u8>) {
        let mut b = Vec::new();
        ebml::write_uint(&mut b, id::TIMESTAMP_SCALE, time::WEBM_TIMESTAMP_SCALE_NS);
        ebml::write_string(&mut b, id::MUXING_APP, "liteenc");
        ebml::write_string(&mut b, id::WRITING_APP, "liteenc");
        // Duration is deliberately omitted: it is unknown while recording,
        // and players treat its absence as "live".
        ebml::write_master(out, id::INFO, &b);
    }

    fn write_tracks(
        out: &mut Vec<u8>,
        tracks: &[Track],
        delays: &[(TrackId, u32)],
        accept: &dyn Fn(Codec) -> bool,
        webm: bool,
    ) -> Result<(), Error> {
        let mut all = Vec::new();
        for t in tracks {
            let codec_id = t
                .codec
                .matroska_id()
                .ok_or_else(|| Error::Mux(format!("{:?} has no Matroska CodecID", t.codec)))?;
            if !accept(t.codec) {
                return Err(Error::Mux(format!(
                    "{:?} is not carried by this muxer",
                    t.codec
                )));
            }

            let mut e = Vec::new();
            ebml::write_uint(&mut e, id::TRACK_NUMBER, t.id.0 as u64);
            ebml::write_uint(&mut e, id::TRACK_UID, t.id.0 as u64);
            ebml::write_uint(&mut e, id::FLAG_LACING, 0);
            ebml::write_string(&mut e, id::CODEC_ID, codec_id);

            match &t.kind {
                TrackKind::Video {
                    width,
                    height,
                    display,
                } => {
                    ebml::write_uint(&mut e, id::TRACK_TYPE, 1);
                    let mut v = Vec::new();
                    ebml::write_uint(&mut v, id::PIXEL_WIDTH, *width as u64);
                    ebml::write_uint(&mut v, id::PIXEL_HEIGHT, *height as u64);
                    if writes_pixel_aspect(t, display.pixel_aspect) {
                        if webm {
                            let display_width =
                                webm_display_width(*width, display.pixel_aspect);
                            ebml::write_uint(&mut v, id::DISPLAY_WIDTH, display_width);
                            ebml::write_uint(
                                &mut v,
                                id::DISPLAY_HEIGHT,
                                u64::from(*height),
                            );
                        } else {
                            let (display_width, display_height) =
                                display.pixel_aspect.picture_shape(*width, *height);
                            ebml::write_uint(&mut v, id::DISPLAY_WIDTH, display_width);
                            ebml::write_uint(&mut v, id::DISPLAY_HEIGHT, display_height);
                            ebml::write_uint(&mut v, id::DISPLAY_UNIT, 3);
                        }
                    }
                    write_colour(&mut v, display.colour);
                    write_projection(&mut v, display.rotation);
                    ebml::write_master(&mut e, id::VIDEO, &v);
                }
                TrackKind::Audio {
                    sample_rate,
                    channels,
                } => {
                    ebml::write_uint(&mut e, id::TRACK_TYPE, 2);
                    let mut a = Vec::new();
                    ebml::write_float(&mut a, id::SAMPLING_FREQUENCY, *sample_rate as f64);
                    ebml::write_uint(&mut a, id::CHANNELS, *channels as u64);
                    ebml::write_master(&mut e, id::AUDIO, &a);
                }
            }

            if let Some(delay) = delay_of(delays, t.id) {
                ebml::write_uint(&mut e, id::CODEC_DELAY, nanoseconds(delay, t)?);
                if t.codec == Codec::Opus {
                    // RFC 7845, section 4.6: at least 80 ms.
                    ebml::write_uint(&mut e, SEEK_PRE_ROLL, 80_000_000);
                }
            }

            // Opus in particular is undecodable without its OpusHead.
            if !t.extra_data.is_empty() {
                ebml::write_bytes(&mut e, id::CODEC_PRIVATE, &t.extra_data);
            } else if t.codec == Codec::Opus {
                return Err(Error::Mux(
                    "Opus track requires OpusHead in extra_data".into(),
                ));
            }

            ebml::write_master(&mut all, id::TRACK_ENTRY, &e);
        }
        ebml::write_master(out, id::TRACKS, &all);
        Ok(())
    }

    /// Append a packet.
    ///
    /// Starts a new cluster on a video keyframe, or when the current cluster
    /// has run long, so every cluster begins at a seekable point.
    ///
    /// On a track with a delay, its time is the one to be stored: later than
    /// when the packet starts by the delay.
    pub(super) fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        self.write_block(pkt, 0)
    }

    /// Append the last packet of a sound track that ends with `padding`
    /// samples per channel which are not meant to be heard.
    pub(super) fn write_last_packet(&mut self, pkt: &Packet, padding: u32) -> Result<(), Error> {
        let track = self.tracks.iter().find(|t| t.id == pkt.track);
        let discard = track.map_or(Ok(0), |track| nanoseconds(padding, track))?;
        self.write_block(pkt, discard)
    }

    fn write_block(&mut self, pkt: &Packet, discard_ns: u64) -> Result<(), Error> {
        if self.finalized {
            return Err(Error::Mux("muxer already finalized".into()));
        }
        let track = self
            .tracks
            .iter()
            .find(|t| t.id == pkt.track)
            .ok_or_else(|| Error::Mux(format!("unknown track {:?}", pkt.track)))?;
        let is_video = track.codec.is_video();
        let track_num = track.id.0 as u64;
        if track.codec == Codec::Mp2
            && FrameHeader::parse(&pkt.data).is_some_and(|header| header.layer == Layer::I)
        {
            return Err(Error::Mux("MPEG audio Layer I is not carried by this muxer".into()));
        }

        let base = match self.cluster_base {
            None => {
                self.cluster_base = Some(pkt.pts);
                pkt.pts
            }
            Some(base) => {
                let long = pkt.pts.saturating_sub(base) >= MAX_CLUSTER_SPAN;
                if (is_video && pkt.keyframe) || long {
                    self.flush_cluster()?;
                    self.cluster_base = Some(pkt.pts);
                    pkt.pts
                } else {
                    base
                }
            }
        };

        let rel_ms = webm_block_offset(pkt.pts, base)?;

        if discard_ns == 0 {
            ebml::write_simple_block(
                &mut self.cluster,
                track_num,
                rel_ms,
                pkt.keyframe,
                &pkt.data,
            );
        } else {
            // Only a `BlockGroup` can say it. The block inside is laid out
            // like a `SimpleBlock`, but has no flag for key frames.
            let mut block = Vec::with_capacity(pkt.data.len() + 8);
            ebml::write_size(&mut block, track_num);
            block.extend_from_slice(&rel_ms.to_be_bytes());
            block.push(0);
            block.extend_from_slice(&pkt.data);
            let mut group = Vec::with_capacity(block.len() + 24);
            ebml::write_bytes(&mut group, id::BLOCK, &block);
            ebml::write_bytes(&mut group, DISCARD_PADDING, &signed(discard_ns));
            ebml::write_master(&mut self.cluster, id::BLOCK_GROUP, &group);
        }
        self.last_pts = self.last_pts.max(pkt.pts);
        Ok(())
    }

    fn flush_cluster(&mut self) -> Result<(), Error> {
        let Some(base) = self.cluster_base else {
            return Ok(());
        };
        if self.cluster.is_empty() {
            return Ok(());
        }

        let mut timestamp = Vec::new();
        ebml::write_uint(&mut timestamp, id::TIMESTAMP, webm_ticks(base));
        let body_len = (timestamp.len() + self.cluster.len()) as u64;
        let mut header = Vec::with_capacity(4 + 8 + timestamp.len());
        ebml::write_id(&mut header, id::CLUSTER);
        ebml::write_size(&mut header, body_len);
        header.extend_from_slice(&timestamp);

        // Write the header and cluster payload straight out instead of
        // copying the whole cluster twice to frame it.
        self.out.write_all(&header)?;
        self.out.write_all(&self.cluster)?;
        self.bytes_written += (header.len() + self.cluster.len()) as u64;
        self.cluster.clear();
        Ok(())
    }

    /// Flush the open cluster so everything written so far is durable.
    pub(super) fn flush(&mut self) -> Result<(), Error> {
        self.flush_cluster()?;
        self.cluster_base = None;
        self.out.flush()?;
        Ok(())
    }

    /// Close the file and report its size.
    pub(super) fn finalize(mut self) -> Result<u64, Error> {
        self.flush()?;
        self.finalized = true;
        Ok(self.bytes_written)
    }

    /// Bytes on disk plus whatever is buffered in the open cluster.
    pub(super) fn bytes_written(&self) -> u64 {
        self.bytes_written + self.cluster.len() as u64
    }

    /// Media duration seen so far.
    pub(super) fn media_duration(&self) -> Duration {
        self.last_pts
    }
}

/// The delay of `track`, if it is on the list.
fn delay_of(delays: &[(TrackId, u32)], track: TrackId) -> Option<u32> {
    delays.iter().find(|(id, _)| *id == track).map(|&(_, delay)| delay)
}

/// How long `samples` of a sound track last.
fn nanoseconds(samples: u32, track: &Track) -> Result<u64, Error> {
    let rate = decoded_rate(track);
    if rate == 0 {
        return Err(Error::Mux(format!("track {:?} has no sample rate", track.id)));
    }
    Ok(frames_to_time(u64::from(samples), rate).as_nanos() as u64)
}

/// A positive number as a signed integer: with a 0 bit in front.
fn signed(value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let used = (64 - value.leading_zeros()) as usize / 8 + 1;
    bytes[bytes.len().saturating_sub(used)..].to_vec()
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

/// WebM's display width in pixels: `width × pixel width ÷ pixel height`,
/// rounded to the nearest whole number, halves up.
fn webm_display_width(width: u32, pixel_aspect: PixelAspect) -> u64 {
    let wide = u128::from(width) * u128::from(pixel_aspect.width());
    let high = u128::from(pixel_aspect.height());
    ((wide + high / 2) / high) as u64
}

fn is_turn(rotation: Rotation) -> bool {
    matches!(
        rotation,
        Rotation::Clockwise90 | Rotation::Half | Rotation::Clockwise270
    )
}

/// Writes a `Colour` element with only the fields that are known, and
/// nothing when none is.
fn write_colour(out: &mut Vec<u8>, colour: Colour) {
    let mut c = Vec::new();
    if colour.matrix != Colour::UNSPECIFIED {
        ebml::write_uint(&mut c, id::MATRIX_COEFFICIENTS, u64::from(colour.matrix));
    }
    if let Some(full_range) = colour.full_range {
        ebml::write_uint(&mut c, id::RANGE, if full_range { 2 } else { 1 });
    }
    if colour.transfer != Colour::UNSPECIFIED {
        ebml::write_uint(
            &mut c,
            id::TRANSFER_CHARACTERISTICS,
            u64::from(colour.transfer),
        );
    }
    if colour.primaries != Colour::UNSPECIFIED {
        ebml::write_uint(&mut c, id::PRIMARIES, u64::from(colour.primaries));
    }
    if !c.is_empty() {
        ebml::write_master(out, id::COLOUR, &c);
    }
}

/// Writes a `Projection` element carrying only `ProjectionPoseRoll` when
/// there is a turn. Matroska roll counts the opposite way to ours.
fn write_projection(out: &mut Vec<u8>, rotation: Rotation) {
    let roll = match rotation {
        Rotation::Clockwise90 => -90.0,
        Rotation::Half => 180.0,
        Rotation::Clockwise270 => 90.0,
        Rotation::None | Rotation::Unsupported => return,
    };
    let mut p = Vec::new();
    ebml::write_float(&mut p, id::PROJECTION_POSE_ROLL, roll);
    ebml::write_master(out, id::PROJECTION, &p);
}

#[cfg(test)]
impl<W: Write> MatroskaMuxer<W> {
    /// Unwrap the writer. Test-only: production code drains bytes through
    /// `finalize`'s byte count, never the writer itself.
    pub(super) fn into_writer(self) -> W {
        self.out
    }
}
