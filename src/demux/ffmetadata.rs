//! Files with tags and chapters alone, as in [`crate::media::tags::ffmetadata`].

use super::Demuxer;
use crate::media::tags::ffmetadata;
use crate::media::{Metadata, Packet, Track};
use crate::Error;

/// Has no tracks and no packets, only [`Demuxer::metadata`].
pub struct FfmetadataDemuxer {
    about: Metadata,
}

impl FfmetadataDemuxer {
    pub fn new(file: &[u8]) -> Result<Self, Error> {
        let about = ffmetadata::read(&String::from_utf8_lossy(file));
        let about = about.ok_or_else(|| {
            Error::Demux(format!("a file with metadata starts with `{}1`", ffmetadata::START))
        })?;
        Ok(FfmetadataDemuxer { about })
    }
}

impl Demuxer for FfmetadataDemuxer {
    fn tracks(&self) -> &[Track] {
        &[]
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(None)
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        Ok(self.about.clone())
    }
}
