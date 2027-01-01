//! What options in front of `-i` change about a file's streams: `-display_rotation`
//! and `-skip_frame`.

use lite_encoder::demux::{Audible, Demuxer, PacketInfo, SkippedTrack};
use lite_encoder::media::{Metadata, Packet, Rotation, Track, TrackId, TrackKind};
use lite_encoder::subtitle::SubtitleTrack;
use lite_encoder::Error;

/// How the pictures are turned, whatever the file says.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Turn {
    /// `-display_rotation`, clockwise.
    pub rotation: Option<Rotation>,
    /// `-display_hflip` and `-display_vflip`.
    pub mirrors: [bool; 2],
}

impl Turn {
    /// The angle is in degrees against the clock.
    pub fn set_angle(&mut self, text: &str) -> Result<(), String> {
        let wrong = || format!("`{text}` is not a number of degrees");
        let angle: f64 = text.parse().map_err(|_| wrong())?;
        if !angle.is_finite() {
            return Err(wrong());
        }
        self.rotation = Some(match angle.rem_euclid(360.0) {
            0.0 => Rotation::None,
            90.0 => Rotation::Clockwise270,
            180.0 => Rotation::Half,
            270.0 => Rotation::Clockwise90,
            _ => return Err(format!("only quarter turns can be kept, not {text} degrees")),
        });
        Ok(())
    }

    /// The turn that all of it comes to. ffmpeg starts anew as well, when there is a
    /// mirror but no angle.
    fn total(self) -> Result<Option<Rotation>, String> {
        let half = |rotation| match rotation {
            Rotation::None => Rotation::Half,
            Rotation::Clockwise90 => Rotation::Clockwise270,
            Rotation::Half => Rotation::None,
            Rotation::Clockwise270 => Rotation::Clockwise90,
            Rotation::Unsupported => Rotation::Unsupported,
        };
        match self.mirrors {
            [false, false] => Ok(self.rotation),
            [true, true] => Ok(Some(half(self.rotation.unwrap_or_default()))),
            _ => Err("a mirror can only be drawn: use the filters hflip or vflip".into()),
        }
    }

    pub fn check(self) -> Result<(), String> {
        self.total().map(drop)
    }
}

/// A file with other streams than it says.
pub struct ChangedDemuxer {
    demuxer: Box<dyn Demuxer>,
    tracks: Vec<Track>,
    /// Only pictures that need no other.
    has_only_keys: bool,
}

impl ChangedDemuxer {
    pub fn new(demuxer: Box<dyn Demuxer>, turn: Turn, has_only_keys: bool) -> Self {
        let mut tracks = demuxer.tracks().to_vec();
        if let Ok(Some(rotation)) = turn.total() {
            for track in &mut tracks {
                if let TrackKind::Video { display, .. } = &mut track.kind {
                    display.rotation = rotation;
                }
            }
        }
        ChangedDemuxer { demuxer, tracks, has_only_keys }
    }
}

impl Demuxer for ChangedDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let tracks = &self.tracks;
        let is_left_out = |track: TrackId, is_key: bool| {
            let is_video = || tracks.iter().any(|own| own.id == track && own.codec.is_video());
            self.has_only_keys && !is_key && is_video()
        };
        loop {
            let packet = self.demuxer.read_packet_if(&mut |info| {
                !is_left_out(info.track, info.keyframe) && wants(info)
            })?;
            match packet {
                Some(packet) if is_left_out(packet.track, packet.keyframe) => {}
                packet => return Ok(packet),
            }
        }
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.demuxer.skipped()
    }

    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        self.demuxer.subtitle_tracks()
    }

    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        self.demuxer.read_subtitles(id)
    }

    fn damage(&self) -> Option<&str> {
        self.demuxer.damage()
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        self.demuxer.metadata()
    }

    fn audible(&self, track: TrackId) -> Audible {
        self.demuxer.audible(track)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_and_mirrors_become_quarter_turns() {
        let total = |angle: Option<&str>, mirrors| {
            let mut turn = Turn { rotation: None, mirrors };
            angle.map_or(Ok(()), |angle| turn.set_angle(angle)).and_then(|_| turn.total())
        };
        let none = [false; 2];
        assert_eq!(total(None, none), Ok(None));
        assert_eq!(total(Some("0"), none), Ok(Some(Rotation::None)));
        assert_eq!(total(Some("90"), none), Ok(Some(Rotation::Clockwise270)));
        assert_eq!(total(Some("-90"), none), Ok(Some(Rotation::Clockwise90)));
        assert_eq!(total(Some("-540.0"), none), Ok(Some(Rotation::Half)));
        assert_eq!(total(Some("90"), [true; 2]), Ok(Some(Rotation::Clockwise90)));
        assert_eq!(total(None, [true; 2]), Ok(Some(Rotation::Half)));
        for (angle, mirrors) in [("45", none), ("x", none), ("inf", none), ("0", [true, false])] {
            assert!(total(Some(angle), mirrors).is_err(), "{angle}");
        }
    }
}
