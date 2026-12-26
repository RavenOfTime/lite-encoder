//! Format registry: what `(container, codec)` this build can read or write.
//!
//! A queryable mirror of the README format matrix. Update both when a cell
//! flips from planned to shipped — this table is what the future CLI will
//! consult to reject an unsupported combination before doing any work.

use crate::media::Codec;
use crate::probe::Container;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Support {
    pub read: bool,
    pub write: bool,
}

/// What this build can do with `codec` inside `container`.
pub fn support(container: Container, codec: Codec) -> Support {
    match container {
        // Elementary H.264 or H.265 read only; nothing else lives in an
        // Annex B file.
        Container::AnnexB => Support {
            read: matches!(codec, Codec::H264 | Codec::H265),
            write: false,
        },
        // WebM is a Matroska subset restricted to a handful of codecs. Both
        // directions: `MkvDemuxer` reads it unchanged (DocType is not
        // load-bearing for the element walk), so a WebM this crate wrote can
        // be read back.
        Container::WebM => Support {
            read: codec.webm_legal(),
            write: codec.webm_legal(),
        },
        // Full Matroska: any codec with a Matroska CodecID, both directions.
        // Raw samples are only read.
        Container::Matroska => Support {
            read: codec.matroska_id().is_some() || matches!(codec, Codec::Pcm(_)),
            write: codec.matroska_id().is_some(),
        },
        // H.264, H.265, AV1 or VP9 video and AAC, Opus or FLAC audio, both
        // directions, and MP3 and MP2 for reading; see `mux::Mp4Muxer` and
        // `demux::Mp4Demuxer`.
        Container::Mp4 => Support {
            read: is_in_mp4(codec)
                || matches!(codec, Codec::Mp3 | Codec::Mp2 | Codec::Mjpeg),
            write: is_in_mp4(codec),
        },
        // Both directions; see `demux::TsDemuxer` and `mux::ts::TsMuxer`.
        Container::MpegTs => both(is_in_mpeg_ts(codec)),
        // Segments of either kind; see `demux::hls` and `mux::hls`.
        Container::Hls => Support {
            read: is_in_mpeg_ts(codec) || is_in_mp4(codec),
            write: is_in_mpeg_ts(codec) || is_in_mp4(codec),
        },
        // Raw pictures only, which are not a `Codec`; see
        // `writes_raw_video`.
        Container::Y4m => Support::default(),
        // One sound track, both directions.
        Container::Wav => both(matches!(codec, Codec::Pcm(_))),
        Container::Flac => both(codec == Codec::Flac),
        Container::Adts => both(codec == Codec::Aac),
        // MP2 has frames of the same kind, but its files are only read.
        Container::Mp3 => Support {
            read: matches!(codec, Codec::Mp3 | Codec::Mp2),
            write: codec == Codec::Mp3,
        },
        // Files of one picture each; see `demux::images` and `mux::images`.
        Container::Image => both(matches!(codec, Codec::Mjpeg | Codec::Png | Codec::Bmp)),
        // See `codec::gif`.
        Container::Gif => both(codec == Codec::Gif),
    }
}

fn both(supported: bool) -> Support {
    Support {
        read: supported,
        write: supported,
    }
}

/// Whether this build can write decoded pictures into `container`; see
/// `mux::Y4mWriter`. Raw video is never read.
pub fn writes_raw_video(container: Container) -> bool {
    container == Container::Y4m
}

pub fn can_read(container: Container, codec: Codec) -> bool {
    support(container, codec).read
}

pub fn can_write(container: Container, codec: Codec) -> bool {
    support(container, codec).write
}

fn is_in_mpeg_ts(codec: Codec) -> bool {
    matches!(
        codec,
        Codec::H264 | Codec::H265 | Codec::Aac | Codec::Mp3 | Codec::Mp2 | Codec::Opus
    )
}

fn is_in_mp4(codec: Codec) -> bool {
    matches!(
        codec,
        Codec::H264
            | Codec::H265
            | Codec::Av1
            | Codec::Vp9
            | Codec::Aac
            | Codec::Opus
            | Codec::Flac
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::format::SampleFormat;

    #[test]
    fn annexb_reads_h264_and_h265() {
        assert!(can_read(Container::AnnexB, Codec::H264));
        assert!(can_read(Container::AnnexB, Codec::H265));
        assert!(!can_read(Container::AnnexB, Codec::Av1));
        assert!(!can_write(Container::AnnexB, Codec::H264));
        assert!(!can_write(Container::AnnexB, Codec::H265));
    }

    #[test]
    fn pictures_are_files_of_their_own() {
        for codec in [Codec::Mjpeg, Codec::Png, Codec::Bmp] {
            assert!(can_read(Container::Image, codec) && can_write(Container::Image, codec));
            assert!(!can_write(Container::Mp4, codec) && !can_write(Container::WebM, codec));
        }
        assert!(can_read(Container::Gif, Codec::Gif) && can_write(Container::Gif, Codec::Gif));
        // Motion JPEG.
        assert!(can_read(Container::Mp4, Codec::Mjpeg));
        assert!(can_read(Container::Matroska, Codec::Mjpeg));
    }

    #[test]
    fn webm_carries_only_webm_legal_codecs() {
        assert!(can_write(Container::WebM, Codec::Av1));
        assert!(can_write(Container::WebM, Codec::Opus));
        assert!(!can_write(Container::WebM, Codec::H264));
        // Read is via `MkvDemuxer`; see `demux::mkv` round-trip test.
        assert!(can_read(Container::WebM, Codec::Av1));
        assert!(!can_read(Container::WebM, Codec::H264));
    }

    #[test]
    fn matroska_reads_and_writes_any_codec_with_a_codec_id() {
        for codec in [Codec::H264, Codec::Av1, Codec::Aac, Codec::Opus] {
            assert!(can_read(Container::Matroska, codec));
            assert!(can_write(Container::Matroska, codec));
        }
        // G.711 has no plain Matroska CodecID; see `Codec::matroska_id`.
        assert!(!can_read(Container::Matroska, Codec::Pcmu));
    }

    #[test]
    fn mp4_reads_and_writes_h264_and_h265() {
        assert!(can_read(Container::Mp4, Codec::H264));
        assert!(can_write(Container::Mp4, Codec::H264));
        assert!(can_read(Container::Mp4, Codec::H265));
        assert!(can_write(Container::Mp4, Codec::H265));
        for codec in [Codec::Av1, Codec::Vp9, Codec::Opus] {
            assert!(can_read(Container::Mp4, codec) && can_write(Container::Mp4, codec));
        }
        assert!(can_write(Container::Mp4, Codec::Aac));
    }

    #[test]
    fn y4m_holds_raw_video_and_no_codec() {
        for codec in Codec::ALL {
            assert_eq!(support(Container::Y4m, *codec), Support::default());
        }
        for container in Container::ALL {
            assert_eq!(writes_raw_video(*container), *container == Container::Y4m);
        }
    }

    #[test]
    fn sound_files_hold_one_codec_each() {
        let pcm = Codec::Pcm(SampleFormat::S24);
        for (container, codec) in [
            (Container::Wav, pcm),
            (Container::Flac, Codec::Flac),
            (Container::Mp3, Codec::Mp3),
            (Container::Adts, Codec::Aac),
        ] {
            assert!(can_read(container, codec) && can_write(container, codec));
            assert!(!can_write(container, Codec::H264));
            assert!(!can_write(container, Codec::Opus));
        }
        assert!(can_read(Container::Mp3, Codec::Mp2));
        assert!(!can_write(Container::Mp3, Codec::Mp2));
    }

    #[test]
    fn some_sound_is_only_read() {
        let pcm = Codec::Pcm(SampleFormat::S16);
        assert!(can_read(Container::Matroska, pcm));
        assert!(!can_write(Container::Matroska, pcm));
        for codec in [Codec::Mp3, Codec::Mp2] {
            assert!(can_read(Container::Mp4, codec));
            assert!(!can_write(Container::Mp4, codec));
            assert!(can_write(Container::Matroska, codec));
        }
        assert!(can_write(Container::Mp4, Codec::Flac));
        assert!(!can_read(Container::WebM, Codec::Flac));
    }

    #[test]
    fn mpeg_ts_and_hls_go_both_ways() {
        for codec in [Codec::H264, Codec::H265, Codec::Aac, Codec::Mp3, Codec::Mp2, Codec::Opus] {
            for container in [Container::MpegTs, Container::Hls] {
                assert!(can_read(container, codec) && can_write(container, codec));
            }
        }
        // Only in segments of MP4.
        for codec in [Codec::Av1, Codec::Flac] {
            assert!(!can_read(Container::MpegTs, codec) && !can_write(Container::MpegTs, codec));
            assert!(can_read(Container::Hls, codec) && can_write(Container::Hls, codec));
        }
    }
}
