//! The track with the timecode of a video track (Apple's QuickTime File Format,
//! "Timecode Media"): one sample, with the number of the first picture.

use crate::media::{Display, Timecode, TrackInfo, TrackKind};

use super::about::Naming;
use super::boxes::{self, bx, Edit, TrakHeader};
use super::{chunk_offset_box, stsc_body, stsz_body, stts_body, Sample, TrackTiming};

/// A track that is still to be written.
pub(super) struct Counted {
    /// The place of the video track.
    pub(super) of: usize,
    timecode: Timecode,
    rate: Rate,
    pub(super) sample: Sample,
}

/// How long most pictures last.
#[derive(Clone, Copy)]
struct Rate {
    timescale: u32,
    ticks: u32,
    /// The numbers that a second has.
    whole: u8,
}

impl Counted {
    /// `None` if the pictures are too many a second, or too few, to be counted. The
    /// sample has no place yet.
    pub(super) fn new(
        of: usize,
        timecode: Timecode,
        timing: &TrackTiming,
        timescale: u32,
    ) -> Option<Self> {
        let mut deltas: Vec<u32> = timing.deltas.clone();
        deltas.sort_unstable();
        let ticks = *deltas.get(deltas.len() / 2).filter(|&&ticks| ticks > 0)?;
        let whole = (u64::from(timescale) * 2 + u64::from(ticks)) / (u64::from(ticks) * 2);
        let whole = u8::try_from(whole).ok().filter(|&whole| whole > 0)?;
        let sample = Sample { offset: 0, size: 0, pts_ticks: 0, length: 0, keyframe: true };
        Some(Counted { of, timecode, rate: Rate { timescale, ticks, whole }, sample })
    }

    pub(super) fn data(&self) -> [u8; 4] {
        self.timecode.count(self.rate.whole).to_be_bytes()
    }

    /// The `trak` box. The pictures come `empty` after the start of the film and are
    /// there for `played`, both in the timescale of the movie.
    pub(super) fn trak(
        &self,
        id: u32,
        (empty, played): (u64, u64),
        media_duration: u64,
        is_quicktime: bool,
    ) -> Vec<u8> {
        let mut edits = vec![Edit { duration: played, media_time: 0 }];
        if empty > 0 {
            edits.insert(0, Edit { duration: empty, media_time: -1 });
        }
        let header = TrakHeader { id, movie_duration: empty + played, media_duration, edits };

        let Rate { timescale, ticks, whole } = self.rate;
        let mut entry = vec![0; 6]; // reserved
        entry.extend(1u16.to_be_bytes()); // data_reference_index
        entry.extend([0; 4]); // reserved
        entry.extend(u32::from(self.timecode.drops()).to_be_bytes()); // flags
        entry.extend(timescale.to_be_bytes());
        entry.extend(ticks.to_be_bytes());
        entry.extend([whole, 0]);
        let entry = bx(b"tmcd", &entry);
        let samples = std::slice::from_ref(&self.sample);
        let lasts = u32::try_from(media_duration).unwrap_or(u32::MAX);
        let mut tables = bx(b"stts", &stts_body(&[lasts]));
        tables.extend(bx(b"stsc", &stsc_body(1)));
        tables.extend(bx(b"stsz", &stsz_body(samples)));
        tables.extend(chunk_offset_box(samples));

        let media_header = if is_quicktime {
            // How to draw it (copy, in no colour), and the numbers: in a plain font of
            // 12 points, black on white.
            let gmin = [&[0; 4][..], &[0, 0x40], &[0x80, 0, 0x80, 0, 0x80, 0], &[0; 4]].concat();
            let font = b"\x09Helvetica";
            let tcmi = [&[0; 8][..], &[0, 12, 0, 0], &[0; 6], &[0xff; 6], font].concat();
            let tmcd = bx(b"tmcd", &bx(b"tcmi", &tcmi));
            bx(b"gmhd", &[bx(b"gmin", &gmin), tmcd].concat())
        } else {
            bx(b"nmhd", &[0; 4])
        };
        let naming = Naming::of_text(TrackInfo::default());
        let kind = TrackKind::Video { width: 0, height: 0, display: Display::default() };
        let handler = b"tmcd";
        let media = boxes::Media { kind: &kind, handler, header: media_header, timescale, group: 0 };
        boxes::any_trak_box(&media, &header, &naming, &entry, &tables)
    }
}
