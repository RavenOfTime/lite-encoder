//! What the segments are made of: transport stream packets, or fragments of
//! an MP4 file.

use std::io::Write;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;

use crate::media::{Codec, Track};
use crate::mux::ts::nal::{nal_kind, NalKind, ParameterSets};
use crate::mux::ts::timing::Unit;
use crate::mux::ts::track::Framing;
use crate::mux::ts::TsWriter;
use crate::mux::{FragmentOptions, FragmentedMp4Muxer};
use crate::Error;

use super::codecs::codec_name;
use super::{Change, SegmentFormat};

/// Follows the parameter sets of a track of H.264 or H.265.
struct Pictures {
    codec: Codec,
    framing: Framing,
    sets: ParameterSets,
    /// Those that say what the pictures are like, as of the last key picture.
    format: Vec<Vec<u8>>,
    /// Those that are in the setup data of the MP4 file. Pictures that came as
    /// Annex B don't have them any more. `None` for all other pictures, which
    /// stay as they are.
    recorded: Option<ParameterSets>,
}

fn owned(nals: Vec<&[u8]>) -> Vec<Vec<u8>> {
    nals.into_iter().map(<[u8]>::to_vec).collect()
}

impl Pictures {
    fn new(track: &Track, format: SegmentFormat) -> Result<Self, Error> {
        let framing = Framing::of(track)?;
        let sets = ParameterSets::from_extra_data(track.codec, &track.extra_data)?;
        let is_converted = format == SegmentFormat::Mp4 && framing == Framing::AnnexB;
        Ok(Pictures {
            codec: track.codec,
            framing,
            format: owned(sets.format()),
            recorded: is_converted.then(|| sets.clone()),
            sets,
        })
    }

    fn look_at(&mut self, unit: &mut Unit) -> Result<Change, Error> {
        let packet = &mut unit.packet;
        let mut change = Change::default();
        if !packet.keyframe && self.recorded.is_none() {
            return Ok(change);
        }
        let nals = self.framing.split(&packet.data)?;
        let kinds: Vec<NalKind> = nals.iter().map(|nal| nal_kind(self.codec, nal)).collect();
        for (nal, kind) in nals.iter().zip(&kinds) {
            match kind {
                NalKind::ParameterSet(_) => {
                    self.sets.note(nal);
                }
                NalKind::Slice(slice) => change.is_independent |= slice.is_closed,
                _ => {}
            }
        }
        if packet.keyframe {
            let format = owned(self.sets.format());
            change.is_new_setup = !self.format.is_empty() && self.format != format;
            self.format = format;
            if let Some(recorded) = self.recorded.as_mut().filter(|sets| **sets != self.sets) {
                recorded.clone_from(&self.sets);
                change.is_new_setup = true;
            }
        }
        if let Some(recorded) = &self.recorded {
            let mut sample = Vec::with_capacity(packet.data.len() + 16);
            for (nal, kind) in nals.iter().zip(&kinds) {
                let is_recorded = match kind {
                    NalKind::ParameterSet(kind) => recorded.of_kind(*kind).any(|set| set == *nal),
                    _ => false,
                };
                if !is_recorded {
                    // A packet over 4 GiB is refused by the MP4 writer.
                    sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                    sample.extend_from_slice(nal);
                }
            }
            packet.data = Bytes::from(sample);
        }
        Ok(change)
    }
}

/// Where the MP4 writer writes to, and the segments are taken from.
#[derive(Clone, Default)]
pub(in crate::mux) struct Shared(Arc<Mutex<Vec<u8>>>);

impl Shared {
    pub(in crate::mux) fn take(&self) -> Vec<u8> {
        std::mem::take(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl Write for Shared {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// An MP4 file in pieces.
struct Fragments {
    muxer: FragmentedMp4Muxer<Shared>,
    output: Shared,
    init_name: String,
    /// The setup data, until it is taken.
    init: Option<Vec<u8>>,
    has_init: bool,
    /// How many files with setup data there were before.
    count: u32,
    /// The unit that comes next was written already, to end the fragment
    /// before it.
    is_written: bool,
}

impl Fragments {
    fn new(tracks: Vec<Track>, stem: &str, count: u32) -> Result<Self, Error> {
        // A fragment for each group of pictures. A segment ends at the end of
        // one.
        let options = FragmentOptions {
            min_duration: Duration::ZERO,
            max_duration: Duration::MAX,
            ..FragmentOptions::default()
        };
        let output = Shared::default();
        Ok(Fragments {
            muxer: FragmentedMp4Muxer::new(output.clone(), tracks, options)?,
            output,
            init_name: match count {
                0 => format!("{stem}_init.mp4"),
                _ => format!("{stem}_init-{count}.mp4"),
            },
            init: None,
            has_init: false,
            count,
            is_written: false,
        })
    }

    /// Move what the MP4 writer wrote to `out`, but for the setup data.
    fn collect(&mut self, out: &mut Vec<u8>) {
        let mut data = self.output.take();
        if !self.has_init && !data.is_empty() {
            let fragments = data.split_off(setup_length(&data));
            self.init = Some(std::mem::replace(&mut data, fragments));
            self.has_init = true;
        }
        out.append(&mut data);
    }
}

/// Where the first fragment of an MP4 file starts.
pub(in crate::mux) fn setup_length(data: &[u8]) -> usize {
    let mut at = 0;
    while let Some(&[a, b, c, d, ref kind @ ..]) = data[at..].first_chunk::<8>() {
        // This crate's writer has no larger boxes in front.
        let size = u32::from_be_bytes([a, b, c, d]) as usize;
        if kind == b"moof" || size < 8 || size > data.len() - at {
            return at;
        }
        at += size;
    }
    data.len()
}

/// `tracks` for the MP4 writer: with the parameter sets as they are now, if
/// the pictures came as Annex B.
fn with_record(tracks: &[Track], pictures: Option<&Pictures>) -> Result<Vec<Track>, Error> {
    let mut tracks = tracks.to_vec();
    let Some((codec, Some(sets))) = pictures.map(|p| (p.codec, p.recorded.as_ref())) else {
        return Ok(tracks);
    };
    for track in tracks.iter_mut().filter(|track| track.codec == codec) {
        track.extra_data = sets.record()?;
    }
    Ok(tracks)
}

enum Kind {
    Ts(Box<TsWriter>),
    Mp4(Box<Fragments>),
}

/// Makes segments of either kind.
pub(super) struct Packager {
    kind: Kind,
    tracks: Vec<Track>,
    pictures: Option<Pictures>,
    stem: String,
    codecs: Option<String>,
}

impl Packager {
    pub(super) fn new(format: SegmentFormat, tracks: Vec<Track>, stem: &str) -> Result<Self, Error> {
        let coded = tracks.iter().find(|track| matches!(track.codec, Codec::H264 | Codec::H265));
        let pictures = coded.map(|track| Pictures::new(track, format)).transpose()?;
        let kind = match format {
            SegmentFormat::Ts => Kind::Ts(Box::new(TsWriter::new(&tracks)?)),
            SegmentFormat::Mp4 => {
                let tracks = with_record(&tracks, pictures.as_ref())?;
                Kind::Mp4(Box::new(Fragments::new(tracks, stem, 0)?))
            }
        };
        Ok(Packager {
            kind,
            tracks,
            pictures,
            stem: stem.to_owned(),
            codecs: None,
        })
    }

    pub(super) fn extension(&self) -> &'static str {
        match self.kind {
            Kind::Ts(_) => "ts",
            Kind::Mp4(_) => "m4s",
        }
    }

    /// The file with the setup data of the segment that is being made.
    pub(super) fn init_name(&self) -> Option<&str> {
        match &self.kind {
            Kind::Ts(_) => None,
            Kind::Mp4(fragments) => Some(&fragments.init_name),
        }
    }

    /// That file, once, when it is complete.
    pub(super) fn take_init(&mut self) -> Option<(&str, Vec<u8>)> {
        match &mut self.kind {
            Kind::Ts(_) => None,
            Kind::Mp4(fragments) => {
                let data = fragments.init.take()?;
                Some((&fragments.init_name, data))
            }
        }
    }

    /// See what the next unit brings, and put it into the form it is written
    /// in.
    pub(super) fn look_at(&mut self, unit: &mut Unit) -> Result<Change, Error> {
        let mut change = match &mut self.pictures {
            Some(pictures) if self.tracks[unit.track].codec == pictures.codec => {
                pictures.look_at(unit)?
            }
            _ => Change {
                is_new_setup: false,
                is_independent: !self.tracks[unit.track].codec.is_video(),
            },
        };
        // Nothing that is shown before a key picture can be missing something
        // when there is nothing.
        change.is_independent |= unit.packet.keyframe && unit.first_shown >= unit.pts;
        if self.codecs.is_none() {
            let sets = self.pictures.as_ref().map(|pictures| &pictures.sets);
            let names: Option<Vec<String>> =
                self.tracks.iter().map(|track| codec_name(track, sets)).collect();
            self.codecs = names.map(|mut names| {
                // Two tracks of the same kind are one codec.
                let mut seen = std::collections::HashSet::new();
                names.retain(|name| seen.insert(name.clone()));
                names.join(",")
            });
        }
        Ok(change)
    }

    pub(super) fn codecs(&self) -> Option<String> {
        self.codecs.clone()
    }

    pub(super) fn write(&mut self, unit: &Unit, out: &mut Vec<u8>) -> Result<(), Error> {
        match &mut self.kind {
            Kind::Ts(writer) => writer.write(unit, out),
            Kind::Mp4(fragments) => {
                if !std::mem::take(&mut fragments.is_written) {
                    fragments.muxer.write_packet(&unit.packet)?;
                    fragments.collect(out);
                }
                Ok(())
            }
        }
    }

    /// Write what is left of the segment. `next` is the key picture that the
    /// next one starts with, if there is one and it has the same setup data.
    pub(super) fn end_segment(
        &mut self,
        next: Option<&Unit>,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        match &mut self.kind {
            Kind::Ts(writer) => writer.end_segment(out),
            Kind::Mp4(fragments) => {
                match next {
                    Some(unit) => {
                        fragments.muxer.write_packet(&unit.packet)?;
                        fragments.is_written = true;
                    }
                    None => fragments.muxer.flush()?,
                }
                fragments.collect(out);
            }
        }
        Ok(())
    }

    /// The next segment has other setup data than those before.
    pub(super) fn start_anew(&mut self) -> Result<(), Error> {
        let has_record = self.pictures.as_ref().is_some_and(|pictures| pictures.recorded.is_some());
        let count = match &self.kind {
            Kind::Mp4(fragments) if has_record => fragments.count + 1,
            // The pictures bring it themselves.
            _ => return Ok(()),
        };
        let tracks = with_record(&self.tracks, self.pictures.as_ref())?;
        self.kind = Kind::Mp4(Box::new(Fragments::new(tracks, &self.stem, count)?));
        Ok(())
    }
}
