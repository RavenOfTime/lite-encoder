//! Files that are nothing but subtitles: `.srt`, `.vtt` and `.ass`.

use super::Demuxer;
use crate::media::{Packet, Track};
use crate::subtitle::{Cue, Format, SubtitleTrack};
use crate::Error;

/// Has no tracks and no packets, and one [`SubtitleTrack`].
pub struct SubtitleDemuxer {
    /// Without cues.
    listed: SubtitleTrack,
    cues: Vec<Cue>,
}

impl SubtitleDemuxer {
    pub fn new(format: Format, file: &[u8]) -> Result<Self, Error> {
        let mut listed = SubtitleTrack::read(format, file)?;
        listed.id = 1;
        let cues = std::mem::take(&mut listed.cues);
        Ok(SubtitleDemuxer { listed, cues })
    }
}

impl Demuxer for SubtitleDemuxer {
    fn tracks(&self) -> &[Track] {
        &[]
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(None)
    }

    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        std::slice::from_ref(&self.listed)
    }

    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        if id != self.listed.id {
            return Err(Error::Demux(format!("there are no subtitles with the number {id}")));
        }
        Ok(SubtitleTrack { cues: self.cues.clone(), ..self.listed.clone() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_one_track() {
        let file = b"00:01.000 --> 00:02.000\nwords";
        let mut demuxer = SubtitleDemuxer::new(Format::WebVtt, &[b"WEBVTT\n\n", &file[..]].concat()).unwrap();
        assert!(demuxer.tracks().is_empty() && demuxer.read_packet().unwrap().is_none());
        assert!(demuxer.subtitle_tracks()[0].cues.is_empty());
        let all = demuxer.subtitles().unwrap();
        assert_eq!((all.len(), all[0].cues.len(), all[0].id), (1, 1, 1));
        assert!(demuxer.read_subtitles(2).is_err());
        assert!(SubtitleDemuxer::new(Format::Srt, b"\0\0\0\x18ftyp").is_err());
    }
}
