//! Timestamp contract for the transcode path.
//!
//! # One timeline end to end
//!
//! Every stage carries presentation time as [`Duration`] on the **job
//! timeline**: monotonic, starting at zero for the recording, *not* the
//! camera's RTP clock. [`crate::source::Timeline`] normalises ingest packets;
//! everything downstream copies that value unchanged.
//!
//! ```text
//! RTSP/RTP  →  Timeline::map  →  Packet.pts  →  Decoder  →  Frame.pts
//!                                                    ↓
//!                                              Encoder  →  Packet.pts
//!                                                    ↓
//!                                           WebmMuxer  →  EBML ticks
//! ```
//!
//! Decoders and encoders must not invent, drop, or reorder timestamps. The
//! H.264 front end takes PTS per access unit; [`crate::codec::av1::Av1Encoder`]
//! tracks rav1e's `input_frameno` so a lagging packet still gets the frame's
//! original PTS. A cache miss or pending entry after `flush` is an encode
//! error, not a silent zero.
//!
//! # WebM time base
//!
//! Matroska timestamps are integer ticks multiplied by `TimestampScale`
//! nanoseconds. We fix the scale at **one millisecond** so cluster timestamps
//! and SimpleBlock offsets stay inside their signed 16-bit relative field for
//! several seconds of media per cluster. PTS values are rounded to the nearest
//! millisecond on write; ingest should not rely on finer resolution than that.
//!
//! rav1e's `time_base` / frame rate is **only** for rate control and keyframe
//! spacing inside the encoder. It does not define mux timestamps.

use std::time::Duration;

use crate::Error;

/// Matroska `TimestampScale` in nanoseconds: one tick is one millisecond.
pub const WEBM_TIMESTAMP_SCALE_NS: u64 = 1_000_000;

/// Maximum span of one WebM cluster. SimpleBlock timestamps are signed 16-bit
/// ticks relative to the cluster timecode, so clusters must be rolled before
/// offsets overflow. Five seconds leaves headroom below ±32 s.
pub const MAX_CLUSTER_SPAN: Duration = Duration::from_secs(5);

/// Convert a job-timeline PTS to WebM/Matroska timestamp ticks, the nearest
/// one and halves up; see module docs.
pub fn webm_ticks(pts: Duration) -> u64 {
    let scale = u128::from(WEBM_TIMESTAMP_SCALE_NS);
    ((pts.as_nanos() + scale / 2) / scale) as u64
}

/// Convert WebM/Matroska timestamp ticks back to a job-timeline PTS.
pub fn from_webm_ticks(ticks: u64) -> Duration {
    Duration::from_nanos(ticks * WEBM_TIMESTAMP_SCALE_NS)
}

/// Convert an MPEG-TS/PES 33-bit PTS (90 kHz clock) to a job-timeline PTS.
pub fn mpegts_pts_to_duration(ticks: u64) -> Duration {
    Duration::from_nanos((u128::from(ticks) * 100_000 / 9) as u64)
}

/// Signed tick offset from `cluster_base` to `pts` for a SimpleBlock.
pub fn webm_block_offset(pts: Duration, cluster_base: Duration) -> Result<i16, Error> {
    let rel = webm_ticks(pts) as i128 - webm_ticks(cluster_base) as i128;
    i16::try_from(rel).map_err(|_| {
        Error::Mux(format!(
            "packet {pts:?} is {rel} ms from cluster base {cluster_base:?}; \
             SimpleBlock offset does not fit i16"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webm_ticks_round_trip_milliseconds() {
        for ms in [0, 1, 40, 1_000, 86_400_000] {
            let pts = Duration::from_millis(ms);
            assert_eq!(from_webm_ticks(webm_ticks(pts)), pts);
        }
    }

    #[test]
    fn webm_ticks_go_to_the_nearest_millisecond() {
        assert_eq!(webm_ticks(Duration::from_nanos(1_499_999)), 1);
        assert_eq!(webm_ticks(Duration::from_nanos(1_500_000)), 2);
        // Two pictures at 30000/1001 to a second.
        assert_eq!(webm_ticks(Duration::from_nanos(66_733_333)), 67);
    }

    #[test]
    fn block_offset_fits_inside_cluster_span() {
        let base = Duration::from_secs(10);
        let last = base + MAX_CLUSTER_SPAN - Duration::from_millis(1);
        assert!(webm_block_offset(last, base).is_ok());
    }

    #[test]
    fn mpegts_pts_converts_90khz_ticks_to_nanoseconds() {
        assert_eq!(mpegts_pts_to_duration(0), Duration::ZERO);
        assert_eq!(mpegts_pts_to_duration(90_000), Duration::from_secs(1));
        assert_eq!(mpegts_pts_to_duration(45_000), Duration::from_millis(500));
    }

    #[test]
    fn block_offset_rejects_overflow() {
        let base = Duration::ZERO;
        let far = base + Duration::from_secs(40);
        assert!(webm_block_offset(far, base).is_err());
    }
}
