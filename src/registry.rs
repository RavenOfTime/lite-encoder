//! Format registry: what `(container, codec)` this build can read or write.
//!
//! A queryable mirror of the README format matrix. Update both when a cell
//! flips from planned to shipped — this table is what the future CLI will
//! consult to reject an unsupported combination before doing any work.

use crate::audio::format::SampleFormat;
use crate::filter::PixelFormat;
use crate::media::{Carried, Codec};
use crate::probe::Container;
use crate::subtitle::Format;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Support {
    pub read: bool,
    pub write: bool,
}

/// What this build can do with `codec` inside `container`.
pub fn support(container: Container, codec: Codec) -> Support {
    match container {
        // Elementary H.264, H.265 or MPEG-4 Part 2; nothing else lives in an
        // Annex B file. Written by `mux::FramesMuxer`.
        Container::AnnexB => both(matches!(codec, Codec::H264 | Codec::H265 | Codec::Mpeg4)),
        // See `demux::ivf` and `mux::ivf`.
        Container::Ivf => both(matches!(codec, Codec::Vp8 | Codec::Vp9 | Codec::Av1)),
        // WebM is a Matroska subset restricted to a handful of codecs. Both
        // directions: `MkvDemuxer` reads it unchanged (DocType is not
        // load-bearing for the element walk), so a WebM this crate wrote can
        // be read back.
        Container::WebM => Support {
            read: codec.webm_legal(),
            write: codec.webm_legal(),
        },
        // Full Matroska: any codec with a Matroska CodecID, both directions.
        Container::Matroska => both(codec.matroska_id().is_some()),
        // H.264, H.265, AV1 or VP9 video and AAC, Opus, FLAC, AC-3, E-AC-3, MP3
        // or MP2 audio and raw samples, both directions, and Motion JPEG for
        // reading; see `mux::Mp4Muxer` and `demux::Mp4Demuxer`. ProRes and FFV1
        // are for files only, not for streaming.
        Container::Mp4 => Support {
            read: is_in_mp4(codec) || is_samples(codec) || is_studio(codec) || is_still(codec),
            write: is_in_mp4(codec) || is_samples(codec) || is_studio(codec) || is_still(codec),
        },
        // Both directions; see `demux::TsDemuxer` and `mux::ts::TsMuxer`.
        Container::MpegTs => both(is_in_mpeg_ts(codec)),
        // Both directions, and AAC and E-AC-3 for reading; see `demux::ps` and
        // `mux::ps`.
        Container::MpegPs => Support {
            read: is_in_mpeg_ps(codec),
            write: is_in_mpeg_ps(codec) && !matches!(codec, Codec::Aac | Codec::Eac3),
        },
        Container::MpegVideo => both(matches!(codec, Codec::Mpeg1Video | Codec::Mpeg2Video)),
        // Both directions, and raw pictures of more kinds for reading; see
        // `demux::avi` and `mux::avi`.
        Container::Avi => Support {
            read: is_in_avi(codec) || matches!(codec, Codec::RawVideo(_)),
            write: is_in_avi(codec) || codec == Codec::RawVideo(PixelFormat::Yuv420p),
        },
        // Both directions, and samples of up to 16 bits for reading; see
        // `demux::flv` and `mux::flv`.
        Container::Flv => Support {
            read: is_in_flv(codec) || codec.sample_bytes().is_some_and(|bytes| bytes <= 2),
            write: is_in_flv(codec),
        },
        // Segments of either kind; see `demux::hls` and `mux::hls`.
        Container::Hls => Support {
            read: is_in_mpeg_ts(codec) || is_in_mp4(codec),
            write: is_in_mpeg_ts(codec) || is_in_mp4(codec),
        },
        // Fragments of MP4 files, and for reading WebM as well; see `mux::dash` and
        // `demux::hls`, which reads both.
        Container::Dash => Support {
            read: is_in_mp4(codec) || can_read(Container::WebM, codec),
            write: is_in_dash(codec),
        },
        // Writing them is decoding, not copying; see `writes_raw_video`.
        Container::Y4m | Container::RawVideo => Support {
            read: matches!(codec, Codec::RawVideo(_)),
            write: false,
        },
        // One sound track, both directions.
        Container::Wav | Container::Aiff => both(is_samples(codec)),
        Container::Pcm(format) => both(codec == Codec::Pcm(format)),
        Container::G711(law) => both(codec == law.codec()),
        Container::Flac => both(codec == Codec::Flac),
        Container::Adts => both(codec == Codec::Aac),
        // Both directions; see `demux::ogg` and `mux::ogg`.
        Container::Ogg => Support {
            read: matches!(codec, Codec::Opus | Codec::Vorbis | Codec::Flac | Codec::THEORA),
            write: matches!(codec, Codec::Opus | Codec::Vorbis | Codec::Flac),
        },
        // Bare frames.
        Container::Ac3 => both(matches!(codec, Codec::Ac3 | Codec::Eac3)),
        Container::Dts => both(codec == Codec::DTS),
        // MP2 has frames of the same kind.
        Container::Mp3 => both(matches!(codec, Codec::Mp3 | Codec::Mp2)),
        // Files of one picture each; see `demux::images` and `mux::images`. The other
        // has them behind each other, see `demux::picture_stream`.
        Container::Image | Container::ImagePipe => match codec {
            Codec::Mjpeg | Codec::Png | Codec::Bmp | Codec::Webp => both(true),
            Codec::Still(kind) => Support { read: true, write: kind.is_written() },
            _ => Support::default(),
        },
        // See `codec::gif`.
        Container::Gif => both(codec == Codec::Gif),
        // See `codec::webp`.
        Container::Webp => both(codec == Codec::Webp),
        // See `holds_subtitles`.
        Container::Srt | Container::WebVtt | Container::Ass => Support::default(),
        // It has no place for a stream.
        Container::Ffmetadata => Support::default(),
        Container::Null | Container::Checksum(_) => Support { read: false, write: true },
    }
}

/// Whether this build reads and writes subtitles of this kind in `container`.
pub fn holds_subtitles(container: Container, format: &Format) -> bool {
    match container {
        // Pictures too, as they are.
        Container::Matroska => *format != Format::MovText,
        Container::WebM => *format == Format::WebVtt,
        Container::Mp4 => *format == Format::MovText,
        file => file.subtitles().as_ref() == Some(format),
    }
}

/// What other subtitles are turned into for `container`, if it can have any.
pub fn usual_subtitles(container: Container) -> Option<Format> {
    match container {
        Container::Matroska => Some(Format::Srt),
        Container::WebM => Some(Format::WebVtt),
        Container::Mp4 => Some(Format::MovText),
        file => file.subtitles(),
    }
}

/// Raw samples, or G.711, which is as easy to cut and count.
fn is_samples(codec: Codec) -> bool {
    codec.sample_bytes().is_some()
}

/// Pictures in a row of which none needs another.
fn is_still(codec: Codec) -> bool {
    matches!(codec, Codec::Mjpeg | Codec::Png)
}

/// What pictures are cut and kept in.
fn is_studio(codec: Codec) -> bool {
    matches!(codec, Codec::ProRes | Codec::FFV1)
}

fn is_in_avi(codec: Codec) -> bool {
    use Codec::{Aac, Ac3, Av1, Eac3, Flac, Mjpeg, Mp2, Mp3, Mpeg4, Png, Vp8, Vp9, H264, H265};
    is_samples(codec)
        || is_studio(codec)
        || matches!(codec, Codec::Mpeg1Video | Codec::Mpeg2Video)
        || matches!(codec, H264 | H265 | Av1 | Vp9 | Vp8 | Mpeg4 | Mjpeg | Png)
        || matches!(codec, Aac | Mp3 | Mp2 | Flac | Ac3 | Eac3)
}

fn is_in_flv(codec: Codec) -> bool {
    use Codec::{Aac, Ac3, Av1, Eac3, Flac, Mp3, Opus, Vp9, H264, H265};
    matches!(codec, H264 | H265 | Av1 | Vp9 | Aac | Mp3 | Opus | Flac | Ac3 | Eac3)
}

fn both(supported: bool) -> Support {
    Support {
        read: supported,
        write: supported,
    }
}

/// Whether this build can write decoded pictures into `container`; see
/// `mux::Y4mWriter`.
pub fn writes_raw_video(container: Container) -> bool {
    matches!(container, Container::Y4m | Container::RawVideo)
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
        Codec::H264
            | Codec::H265
            | Codec::Mpeg1Video
            | Codec::Mpeg2Video
            | Codec::Mpeg4
            | Codec::Aac
            | Codec::Mp3
            | Codec::Mp2
            | Codec::Opus
            | Codec::Ac3
            | Codec::Eac3
            | Codec::DTS
    )
}

fn is_in_mpeg_ps(codec: Codec) -> bool {
    matches!(
        codec,
        Codec::Mpeg1Video
            | Codec::Mpeg2Video
            | Codec::H264
            | Codec::H265
            | Codec::Mp2
            | Codec::Mp3
            | Codec::Aac
            | Codec::Ac3
            | Codec::Eac3
            | Codec::Pcm(SampleFormat::S16 | SampleFormat::S24)
            | Codec::Carried(Carried::Dts)
    )
}

fn is_in_mp4(codec: Codec) -> bool {
    matches!(
        codec,
        Codec::H264
            | Codec::H265
            | Codec::Av1
            | Codec::Vp9
            | Codec::Mpeg4
            | Codec::Aac
            | Codec::Opus
            | Codec::Flac
            | Codec::Ac3
            | Codec::Eac3
            | Codec::Alac
            | Codec::Mpeg1Video
            | Codec::Mpeg2Video
            | Codec::Carried(Carried::Dts)
            | Codec::Mp3
            | Codec::Mp2
    )
}

/// What browsers and players take from the segments of a manifest.
fn is_in_dash(codec: Codec) -> bool {
    matches!(
        codec,
        Codec::H264
            | Codec::H265
            | Codec::Av1
            | Codec::Vp9
            | Codec::Aac
            | Codec::Opus
            | Codec::Flac
            | Codec::Ac3
            | Codec::Eac3
            | Codec::Mp3
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::still::StillKind;
    use crate::filter::PixelFormat;

    #[test]
    fn bare_streams_hold_one_kind_of_video() {
        for codec in Codec::ALL {
            let is_nal = matches!(codec, Codec::H264 | Codec::H265 | Codec::Mpeg4);
            assert_eq!(support(Container::AnnexB, *codec), both(is_nal));
            let is_open = matches!(codec, Codec::Vp8 | Codec::Vp9 | Codec::Av1);
            assert_eq!(support(Container::Ivf, *codec), both(is_open));
        }
    }

    #[test]
    fn pictures_are_files_of_their_own() {
        for codec in [Codec::Mjpeg, Codec::Png, Codec::Bmp, Codec::Webp] {
            assert!(can_read(Container::Image, codec) && can_write(Container::Image, codec));
            assert!(!can_write(Container::WebM, codec) && !can_write(Container::Dash, codec));
            // Motion JPEG, and PNG as a video.
            let is_video = matches!(codec, Codec::Mjpeg | Codec::Png);
            assert_eq!(support(Container::Mp4, codec), both(is_video));
        }
        let of = |kind| support(Container::Image, Codec::Still(kind));
        assert_eq!((of(StillKind::Tiff), of(StillKind::Psd).write), (both(true), false));
        assert!(can_read(Container::Gif, Codec::Gif) && can_write(Container::Gif, Codec::Gif));
        assert!(can_read(Container::Webp, Codec::Webp) && can_write(Container::Webp, Codec::Webp));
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
        // A picture that is a file of its own.
        assert!(!can_read(Container::Matroska, Codec::Bmp));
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
            assert_eq!(support(Container::RawVideo, *codec), Support::default());
        }
        for container in Container::ALL {
            // `-f null` takes everything there is, so it isn't raw video's alone.
            if container.is_for_tests() {
                continue;
            }
            let is_raw = matches!(container, Container::Y4m | Container::RawVideo);
            assert_eq!(writes_raw_video(*container), is_raw);
            let raw = Codec::RawVideo(PixelFormat::Yuv420p);
            // Writing y4m and yuv is decoding; AVI holds pictures as they are.
            let is_avi = *container == Container::Avi;
            let read = is_raw || is_avi;
            assert_eq!(support(*container, raw), Support { read, write: is_avi });
        }
    }

    #[test]
    fn sound_files_hold_one_codec_each() {
        let pcm = Codec::Pcm(SampleFormat::S24);
        for (container, codec) in [
            (Container::Wav, pcm),
            (Container::Flac, Codec::Flac),
            (Container::Mp3, Codec::Mp3),
            (Container::Mp3, Codec::Mp2),
            (Container::Adts, Codec::Aac),
            (Container::Ac3, Codec::Ac3),
            (Container::Ac3, Codec::Eac3),
            (Container::Dts, Codec::DTS),
            (Container::Pcm(SampleFormat::S24), pcm),
        ] {
            assert!(can_read(container, codec) && can_write(container, codec));
            assert!(!can_write(container, Codec::H264));
            assert!(!can_write(container, Codec::Opus));
        }
    }

    #[test]
    fn what_subtitles_become_can_be_stored() {
        let pictures = Format::Other("S_HDMV/PGS".into());
        for container in Container::ALL {
            let usual = usual_subtitles(*container);
            assert!(usual.is_none_or(|format| holds_subtitles(*container, &format)));
            let is_matroska = *container == Container::Matroska;
            assert_eq!(holds_subtitles(*container, &pictures), is_matroska);
        }
        assert!(holds_subtitles(Container::Matroska, &Format::Ass));
        assert!(!holds_subtitles(Container::Srt, &Format::Ass));
        assert!(usual_subtitles(Container::MpegTs).is_none());
    }

    #[test]
    fn ogg_holds_the_codecs_of_xiph() {
        for codec in Codec::ALL {
            let is_sound = matches!(codec, Codec::Opus | Codec::Vorbis | Codec::Flac);
            assert_eq!(can_read(Container::Ogg, *codec), is_sound || *codec == Codec::THEORA);
            assert_eq!(can_write(Container::Ogg, *codec), is_sound);
        }
    }

    #[test]
    fn films_hold_most_sound() {
        let pcm = Codec::Pcm(SampleFormat::S16);
        for codec in [pcm, Codec::Pcma, Codec::Pcmu] {
            for container in [Container::Matroska, Container::Mp4, Container::Avi, Container::Wav, Container::Aiff] {
                assert!(can_read(container, codec) && can_write(container, codec));
            }
            assert!(!can_write(Container::Hls, codec) && !can_write(Container::MpegTs, codec));
        }
        for codec in [Codec::Mp3, Codec::Mp2, Codec::Flac] {
            assert!(can_read(Container::Mp4, codec) && can_write(Container::Mp4, codec));
            assert!(can_write(Container::Matroska, codec));
            assert!(!can_read(Container::WebM, codec) && !can_write(Container::WebM, codec));
        }
    }

    #[test]
    fn programme_streams_hold_what_is_on_discs() {
        for codec in Codec::ALL {
            let is_mpeg = matches!(codec, Codec::Mpeg1Video | Codec::Mpeg2Video);
            assert_eq!(support(Container::MpegVideo, *codec), Support { read: is_mpeg, write: is_mpeg });
            let has = Support { read: true, write: true };
            assert!(!is_mpeg || support(Container::MpegPs, *codec) == has);
        }
        for codec in [Codec::Mp2, Codec::Mp3, Codec::Ac3, Codec::DTS, Codec::Pcm(SampleFormat::S24)] {
            assert!(can_read(Container::MpegPs, codec) && can_write(Container::MpegPs, codec));
        }
        for codec in [Codec::Aac, Codec::Eac3] {
            assert!(can_read(Container::MpegPs, codec) && !can_write(Container::MpegPs, codec));
        }
        for codec in [Codec::Opus, Codec::Vp9, Codec::Av1] {
            assert!(!can_read(Container::MpegPs, codec) && !can_write(Container::MpegPs, codec));
        }
    }

    #[test]
    fn mpeg_ts_and_hls_go_both_ways() {
        let sound = [Codec::Aac, Codec::Mp3, Codec::Mp2, Codec::Opus, Codec::Ac3, Codec::Eac3];
        for codec in [Codec::H264, Codec::H265, Codec::Mpeg2Video].into_iter().chain(sound) {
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
