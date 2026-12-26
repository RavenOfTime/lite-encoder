//! The master playlist: RFC 8216, section 4.3.4.

use std::fmt::Write;
use std::path::Path;

use crate::Error;

use super::Summary;

/// One rendition of a programme.
#[derive(Debug, Clone)]
pub struct Variant {
    /// Where its media playlist is, as seen from the master playlist.
    pub uri: String,
    /// What [`HlsMuxer::finalize`](super::HlsMuxer::finalize) said of it.
    pub summary: Summary,
}

/// A master playlist that lists `variants`. Many players start with the first
/// one.
pub fn master_playlist(variants: &[Variant]) -> Result<String, Error> {
    let mut out = String::from("#EXTM3U\n");
    for Variant { uri, summary } in variants {
        if uri.is_empty() || uri.starts_with('#') || uri.chars().any(char::is_control) {
            return Err(Error::Mux(format!("{uri:?} can't be the name of a playlist")));
        }
        // Writing to a string can't fail.
        let _ = write!(
            out,
            "#EXT-X-STREAM-INF:BANDWIDTH={},AVERAGE-BANDWIDTH={}",
            summary.peak_bandwidth, summary.average_bandwidth
        );
        if let Some(codecs) = &summary.codecs {
            let _ = write!(out, ",CODECS=\"{codecs}\"");
        }
        if let Some((width, height)) = summary.resolution {
            let _ = write!(out, ",RESOLUTION={width}x{height}");
        }
        if let Some(rate) = summary.frame_rate {
            let _ = write!(out, ",FRAME-RATE={rate:.3}");
        }
        let _ = writeln!(out, "\n{uri}");
    }
    Ok(out)
}

/// Write [`master_playlist`] to a file, in one step.
pub fn write_master_playlist(path: impl AsRef<Path>, variants: &[Variant]) -> Result<(), Error> {
    super::replace_file(path.as_ref(), master_playlist(variants)?.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_with_what_is_known_of_them() {
        let summary = Summary {
            peak_bandwidth: 2_500_000,
            average_bandwidth: 2_000_000,
            codecs: Some("avc1.64001f,mp4a.40.2".into()),
            resolution: Some((1280, 720)),
            frame_rate: Some(30_000.0 / 1001.0),
            bytes: 0,
        };
        let sound = Summary {
            peak_bandwidth: 64_000,
            average_bandwidth: 64_000,
            codecs: None,
            resolution: None,
            frame_rate: None,
            bytes: 0,
        };
        let variant = |uri: &str, summary: &Summary| Variant {
            uri: uri.into(),
            summary: summary.clone(),
        };
        let text = master_playlist(&[variant("hd/a.m3u8", &summary), variant("b.m3u8", &sound)]);
        let expected = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=2500000,AVERAGE-BANDWIDTH=2000000,\
            CODECS=\"avc1.64001f,mp4a.40.2\",RESOLUTION=1280x720,FRAME-RATE=29.970\nhd/a.m3u8\n\
            #EXT-X-STREAM-INF:BANDWIDTH=64000,AVERAGE-BANDWIDTH=64000\nb.m3u8\n";
        assert_eq!(text.unwrap(), expected);
        for uri in ["", "#a", "a\nb"] {
            assert!(master_playlist(&[variant(uri, &sound)]).is_err());
        }
    }
}
